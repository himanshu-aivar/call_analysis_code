#!/usr/bin/env python3
"""
AWS Batch Entrypoint for PCA Ensemble Whisper Service
This script handles the batch processing workflow:
1. Parse batch files JSON from environment variable
2. Process each file sequentially:
   - Fetch input audio from S3
   - Run 3-model ensemble transcription (WhisperX + AI4Bharat + TheAINerd)
   - Merge results using advanced Hindi text merging
   - Upload results to S3
   - Update DynamoDB metadata
"""

import os
import sys
import json
import logging
import tempfile
import boto3
import asyncio
from urllib.parse import urlparse
from datetime import datetime
from typing import List, Dict, Any
from decimal import Decimal

# Import ensemble components
from helpers import (
    cleanup,
    load_ensemble_models,
    transcribe_with_ensemble,
    merge_ensemble_results
)
from audio_process import preprocess_audio, validate_audio_file, validate_audio_quality

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def initialize_gpu_optimizations():
    """Initialize GPU optimizations for better performance"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.cuda.set_per_process_memory_fraction(0.9)
            torch.cuda.empty_cache()
            logger.info("GPU optimizations initialized")
            return True
        else:
            logger.info("CUDA not available, skipping GPU optimizations")
            return False
    except Exception as e:
        logger.warning(f"Failed to initialize GPU optimizations: {e}")
        return False

def convert_floats_to_decimals(obj):
    """Recursively convert float values to Decimal for DynamoDB compatibility"""
    import numpy as np
    
    if isinstance(obj, (float, np.floating)):
        return Decimal(str(obj))
    elif isinstance(obj, (int, np.integer)):
        return int(obj)
    elif isinstance(obj, dict):
        return {key: convert_floats_to_decimals(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_floats_to_decimals(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return convert_floats_to_decimals(obj.tolist())
    else:
        return obj

def parse_s3_uri(s3_uri):
    """Parse S3 URI to get bucket and key"""
    if not s3_uri.startswith('s3://'):
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    parsed = urlparse(s3_uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip('/')
    return bucket, key

def download_from_s3(s3_uri, local_path):
    """Download file from S3"""
    try:
        bucket, key = parse_s3_uri(s3_uri)
        logger.info(f"Downloading from s3://{bucket}/{key} to {local_path}")
        s3_client = boto3.client('s3')
        s3_client.download_file(bucket, key, local_path)
        logger.info(f"Successfully downloaded file to {local_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to download from S3: {e}")
        return False

def upload_to_s3(local_path, s3_uri):
    """Upload file to S3"""
    try:
        bucket, key = parse_s3_uri(s3_uri)
        logger.info(f"Uploading {local_path} to s3://{bucket}/{key}")
        s3_client = boto3.client('s3')
        s3_client.upload_file(local_path, bucket, key)
        logger.info(f"Successfully uploaded file to s3://{bucket}/{key}")
        return True
    except Exception as e:
        logger.error(f"Failed to upload to S3: {e}")
        return False

def update_dynamodb_metadata(call_id, metadata, status='completed'):
    """Update unified DynamoDB table with processing metadata"""
    try:
        table_name = os.environ.get('DYNAMODB_TABLE')
        if not table_name:
            logger.error("DYNAMODB_TABLE environment variable is required")
            return False

        logger.info(f"Updating DynamoDB for call_id: {call_id}, status: {status}, table: {table_name}")
        
        dynamodb = boto3.resource('dynamodb')
        table = dynamodb.Table(table_name)

        current_timestamp = datetime.utcnow().isoformat()

        if status == 'completed':
            # Update expression for completed status
            update_expression = 'SET processing_stage = :stage, updated_at = :updated, transcription_status = :status, transcript_location = :location, processing_metadata = :metadata'
            expression_values = {
                ':stage': 'transcription',
                ':updated': current_timestamp,
                ':status': 'completed',
                ':location': metadata.get('output_path'),
                ':metadata': convert_floats_to_decimals(metadata)
            }

            # Add additional output path if present
            additional_output_path = metadata.get('additional_output_path')
            if additional_output_path is not None:
                update_expression += ', additional_output_path = :additional_path'
                expression_values[':additional_path'] = additional_output_path

            logger.info(f"Executing DynamoDB update with expression: {update_expression}")
            logger.info(f"Expression values: {expression_values}")
            
            response = table.update_item(
                Key={'jobid': call_id},
                UpdateExpression=update_expression,
                ExpressionAttributeValues=expression_values
            )
            logger.info(f"DynamoDB update response: {response}")

        elif status == 'failed':
            # Update expression for failed status
            logger.info(f"Updating DynamoDB with failed status for call_id: {call_id}")
            response = table.update_item(
                Key={'jobid': call_id},
                UpdateExpression='SET processing_stage = :stage, updated_at = :updated, transcription_status = :status, error_message = :error',
                ExpressionAttributeValues={
                    ':stage': 'transcription',
                    ':updated': current_timestamp,
                    ':status': 'failed',
                    ':error': metadata.get('error', 'Unknown error')
                }
            )
            logger.info(f"DynamoDB update response: {response}")

        logger.info(f"Successfully updated unified DynamoDB metadata for call_id: {call_id} with transcription status: {status}")
        return True
    except Exception as e:
        logger.error(f"Failed to update unified DynamoDB: {e}")
        logger.error(f"Error details: {type(e).__name__}: {str(e)}")
        return False

async def process_single_file(file_info: Dict[str, Any], ensemble_models: Dict, temp_dir: str = None,
                            transcript_output_s3: str = None) -> Dict[str, Any]:
    """Process a single file with ensemble transcription"""
    call_id = file_info['call_id']
    file_path = file_info['file_path']
    file_metadata = file_info.get('file_metadata', {})

    logger.info(f"Processing file for call_id: {call_id}")
    logger.info(f"Input: {file_path}")

    try:
        # Download audio file
        local_audio_path = os.path.join(temp_dir, f"{call_id}_audio.wav")
        if not download_from_s3(file_path, local_audio_path):
            raise Exception("Failed to download audio file from S3")

        # Validate audio file
        if not validate_audio_file(local_audio_path):
            raise Exception("Invalid audio file format or corrupted file")

        # Validate audio quality
        quality_metrics = validate_audio_quality(local_audio_path)
        if not quality_metrics.get("valid", False):
            logger.warning(f"Audio quality issues detected: {quality_metrics}")

        # Preprocess audio
        logger.info("Preprocessing audio for improved accuracy...")
        processed_audio_path = os.path.join(temp_dir, f"{call_id}_processed_audio.wav")

        enable_noise_reduction = os.environ.get('ENABLE_NOISE_REDUCTION', 'false').lower() == 'true'
        enable_vad = os.environ.get('ENABLE_VAD', 'false').lower() == 'true'  # Disable VAD by default to prevent speech cutting
        enable_normalization = os.environ.get('ENABLE_NORMALIZATION', 'false').lower() == 'true'

        try:
            preprocess_audio(
                local_audio_path,
                processed_audio_path,
                enable_noise_reduction=enable_noise_reduction,
                enable_vad=enable_vad,
                enable_normalization=enable_normalization
            )
            audio_path_for_processing = processed_audio_path
            logger.info("Audio preprocessing completed successfully")
        except Exception as e:
            logger.warning(f"Audio preprocessing failed, using original audio: {e}")
            audio_path_for_processing = local_audio_path

        # Run ensemble transcription
        logger.info(f"Running ensemble transcription for call_id: {call_id}")
        ensemble_result = transcribe_with_ensemble(
            audio_path_for_processing,
            call_id,
            ensemble_models
        )

        # Save results to temporary file
        output_path = os.path.join(temp_dir, f"{call_id}_ensemble.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(ensemble_result, f, indent=2, default=str, ensure_ascii=False)

        # Generate output S3 paths
        if transcript_output_s3.endswith('/'):
            base_output_path = transcript_output_s3
        else:
            base_output_path = transcript_output_s3.rsplit('/', 1)[0] + '/'

        transcript_output_s3_path = f"{base_output_path}{call_id}_ensemble.json"
        # Two-bucket strategy: Primary output goes to OUTPUT_BUCKET, additional output to ADDITIONAL_OUTPUT_BUCKET
        additional_output_bucket = os.environ.get('ADDITIONAL_OUTPUT_BUCKET')
        if not additional_output_bucket:
            logger.warning("ADDITIONAL_OUTPUT_BUCKET not set, skipping additional upload")
            additional_output_s3 = None
        else:
            additional_output_s3 = f"s3://{additional_output_bucket}/output/{call_id}_ensemble.json"

        # Upload results to S3
        if not upload_to_s3(output_path, transcript_output_s3_path):
            raise Exception("Failed to upload transcript to S3")

        if additional_output_s3:
            if not upload_to_s3(output_path, additional_output_s3):
                logger.warning(f"Failed to upload transcript to additional bucket: {additional_output_s3}")
            else:
                logger.info(f"Successfully uploaded transcript to additional bucket: {additional_output_s3}")

        # Prepare metadata for DynamoDB
        metadata = {
            'call_id': call_id,
            'input_path': file_path,
            'output_path': transcript_output_s3_path,
            'additional_output_path': additional_output_s3,
            'ensemble_strategy': ensemble_result.get('strategy', 'unknown'),
            'confidence': ensemble_result.get('confidence', 0.0),
            'language': ensemble_result.get('language', 'unknown'),
            'total_words': ensemble_result.get('stats', {}).get('final_words', 0),
            'total_chars': ensemble_result.get('stats', {}).get('final_chars', 0),
            'successful_models': ensemble_result.get('stats', {}).get('successful_models', 0),
            'total_models': ensemble_result.get('stats', {}).get('total_models', 3),
            'processed_at': datetime.utcnow().isoformat(),
            'file_metadata': file_metadata,
            'audio_quality': quality_metrics
        }

        metadata = convert_floats_to_decimals(metadata)
        
        logger.info(f"Calling update_dynamodb_metadata for call_id: {call_id} with status: completed")
        update_result = update_dynamodb_metadata(call_id, metadata, 'completed')
        logger.info(f"DynamoDB update result: {update_result}")

        logger.info(f"Successfully processed call_id: {call_id}")

        return {
            'status': 'success',
            'call_id': call_id,
            'input_path': file_path,
            'output_path': transcript_output_s3_path,
            'additional_output_path': additional_output_s3,
            'strategy': ensemble_result.get('strategy', 'unknown'),
            'confidence': ensemble_result.get('confidence', 0.0),
            'total_words': ensemble_result.get('stats', {}).get('final_words', 0),
            'successful_models': ensemble_result.get('stats', {}).get('successful_models', 0),
            'language': ensemble_result.get('language', 'unknown'),
            'processing_time': datetime.utcnow().isoformat()
        }

    except Exception as e:
        logger.error(f"Failed to process call_id {call_id}: {e}")

        try:
            if transcript_output_s3.endswith('/'):
                base_output_path = transcript_output_s3
            else:
                base_output_path = transcript_output_s3.rsplit('/', 1)[0] + '/'

            transcript_output_s3_path = f"{base_output_path}{call_id}_ensemble.json"
            additional_output_bucket = os.environ.get('ADDITIONAL_OUTPUT_BUCKET')
            if additional_output_bucket:
                additional_output_s3 = f"s3://{additional_output_bucket}/output/{call_id}_ensemble.json"
            else:
                additional_output_s3 = None

            error_metadata = {
                'call_id': call_id,
                'input_path': file_path,
                'output_path': transcript_output_s3_path,
                'additional_output_path': additional_output_s3,
                'error': str(e),
                'processed_at': datetime.utcnow().isoformat(),
                'file_metadata': file_metadata
            }

            error_metadata = convert_floats_to_decimals(error_metadata)
            update_dynamodb_metadata(call_id, error_metadata, 'failed')
        except:
            pass

        return {
            'status': 'error',
            'call_id': call_id,
            'error': str(e),
            'processing_time': datetime.utcnow().isoformat()
        }

async def main():
    """Main batch processing function"""
    try:
        # Initialize GPU optimizations
        initialize_gpu_optimizations()

        # Get environment variables
        batch_files_s3_uri = os.environ.get('BATCH_FILES_S3_URI')
        transcript_output_s3 = os.environ.get('TRANSCRIPT_OUTPUT_S3')

        # Validate required environment variables
        if not batch_files_s3_uri:
            raise ValueError("BATCH_FILES_S3_URI environment variable is required")
        if not transcript_output_s3:
            raise ValueError("TRANSCRIPT_OUTPUT_S3 environment variable is required")

        logger.info(f"Starting Ensemble Whisper batch processing")
        logger.info(f"Batch files S3 URI: {batch_files_s3_uri}")
        logger.info(f"Transcript output S3: {transcript_output_s3}")

        # Load ensemble models
        logger.info("Loading ensemble models...")
        ensemble_models = load_ensemble_models()
        logger.info("Ensemble models loaded successfully")

        # Create temporary directory for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            # Download batch files JSON from S3
            batch_files_json_path = os.path.join(temp_dir, "batch_files.json")
            if not download_from_s3(batch_files_s3_uri, batch_files_json_path):
                raise Exception("Failed to download batch files JSON from S3")

            # Read and parse batch files JSON
            try:
                with open(batch_files_json_path, 'r') as f:
                    batch_files = json.load(f)
                if not isinstance(batch_files, list):
                    raise ValueError("BATCH_FILES_S3_URI must contain a JSON array")
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in batch files: {e}")

            logger.info(f"Loaded {len(batch_files)} files for processing")

            results = []

            # Process each file sequentially
            for i, file_info in enumerate(batch_files, 1):
                logger.info(f"Processing file {i}/{len(batch_files)}")

                if not isinstance(file_info, dict):
                    logger.error(f"Invalid file info structure at index {i-1}")
                    continue

                if 'call_id' not in file_info or 'file_path' not in file_info:
                    logger.error(f"Missing required fields in file info at index {i-1}")
                    continue

                # Process the file
                result = await process_single_file(
                    file_info, ensemble_models, temp_dir, transcript_output_s3
                )
                results.append(result)

                logger.info(f"Completed file {i}/{len(batch_files)}")

            # Print summary for logging
            successful_count = sum(1 for r in results if r['status'] == 'success')
            failed_count = len(results) - successful_count

            summary = {
                'batch_status': 'completed',
                'total_files': len(batch_files),
                'successful': successful_count,
                'failed': failed_count,
                'results': results,
                'processing_time': datetime.utcnow().isoformat()
            }

            print(json.dumps(summary, indent=2, ensure_ascii=False))

            if failed_count > 0:
                logger.warning(f"Batch processing completed with {failed_count} failures")
                sys.exit(1)
            else:
                logger.info(f"Batch processing completed successfully for all {len(batch_files)} files")

    except Exception as e:
        logger.error(f"Ensemble Whisper batch processing failed: {e}")

        print(json.dumps({
            'batch_status': 'error',
            'error': str(e),
            'processing_time': datetime.utcnow().isoformat()
        }, indent=2, ensure_ascii=False))

        sys.exit(1)

if __name__ == "__main__":
    import torch
    asyncio.run(main())

