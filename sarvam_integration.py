#!/usr/bin/env python3
"""
Sarvam AI Integration for PCA Batch Processing
Handles Sarvam AI API calls for transcription using the official SDK
"""

import os
import json
import logging
import time
import tempfile
import shutil
from typing import Dict, Any, Optional
from pathlib import Path
from sarvamai import SarvamAI
import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

class SarvamAIClient:
    """Client for Sarvam AI API integration using official SDK"""
    
    # Language mapping for Sarvam AI supported Indian languages
    LANGUAGE_MAPPING = {
        # Hindi
        "hi": "hi-IN",
        "hindi": "hi-IN",
        "hi-IN": "hi-IN",
        
        # English
        "en": "en-IN", 
        "english": "en-IN",
        "en-IN": "en-IN",
        
        # Bengali
        "bn": "bn-IN",
        "bengali": "bn-IN", 
        "bn-IN": "bn-IN",
        
        # Gujarati
        "gu": "gu-IN",
        "gujarati": "gu-IN",
        "gu-IN": "gu-IN",
        
        # Kannada
        "kn": "kn-IN",
        "kannada": "kn-IN",
        "kn-IN": "kn-IN",
        
        # Malayalam
        "ml": "ml-IN",
        "malayalam": "ml-IN",
        "ml-IN": "ml-IN",
        
        # Marathi
        "mr": "mr-IN",
        "marathi": "mr-IN",
        "mr-IN": "mr-IN",
        
        # Odia
        "od": "od-IN",
        "odia": "od-IN",
        "od-IN": "od-IN",
        
        # Punjabi
        "pa": "pa-IN",
        "punjabi": "pa-IN",
        "pa-IN": "pa-IN",
        
        # Tamil
        "ta": "ta-IN",
        "tamil": "ta-IN",
        "ta-IN": "ta-IN",
        
        # Telugu
        "te": "te-IN",
        "telugu": "te-IN",
        "te-IN": "te-IN",
        
        # Urdu
        "ur": "ur-IN",
        "urdu": "ur-IN",
        "ur-IN": "ur-IN"
    }
    
    def __init__(self, api_key: str = None):
        """
        Initialize Sarvam AI client
        
        Args:
            api_key: Sarvam AI API key
        """
        self.api_key = api_key or self._get_api_key_from_secrets()
        self.client = SarvamAI(api_subscription_key=self.api_key)
        
        logger.info("Sarvam AI SDK client initialized")
    
    def _get_api_key_from_secrets(self) -> str:
        """Retrieve Sarvam AI API key from AWS Secrets Manager"""
        try:
            # Get secret name from environment
            secret_name = os.getenv("SARVAM_API_KEY_SECRET_NAME")
            if not secret_name:
                raise ValueError("SARVAM_API_KEY_SECRET_NAME environment variable is required")
            
            # Create Secrets Manager client
            secrets_client = boto3.client('secretsmanager')
            
            # Get the secret value
            response = secrets_client.get_secret_value(SecretId=secret_name)
            
            # Parse the secret string
            secret_string = response['SecretString']
            
            # If it's JSON, parse it; otherwise use as-is
            try:
                secret_data = json.loads(secret_string)
                return secret_data.get('sarvam_api_key', secret_data.get('api_key', secret_string))
            except json.JSONDecodeError:
                return secret_string
                
        except Exception as e:
            logger.error(f"Failed to retrieve Sarvam API key from Secrets Manager: {e}")
            raise ValueError(f"Failed to retrieve Sarvam API key from Secrets Manager: {e}")
    
    @classmethod
    def get_supported_languages(cls):
        """Get list of supported Indian languages"""
        return list(set(cls.LANGUAGE_MAPPING.values()))
    
    @classmethod
    def map_language_code(cls, language):
        """Map language input to Sarvam AI language code"""
        if language == "unknown":
            return "unknown"  # Let Sarvam AI auto-detect
        
        mapped_code = cls.LANGUAGE_MAPPING.get(language.lower(), language)
        return mapped_code
    
    def _enhance_speaker_diarization(self, entries):
        """Enhanced speaker diarization post-processing"""
        formatted_segments = []
        
        for i, entry in enumerate(entries):
            segment = {
                'start': entry.get('start_time_seconds', 0.0),
                'end': entry.get('end_time_seconds', 0.0),
                'text': entry.get('transcript', ''),
                'speaker': entry.get('speaker_id', 'SPEAKER_00'),
                'confidence': entry.get('confidence', 1.0),
                'segment_id': i
            }
            
            # Add speaker transition detection
            if i > 0:
                prev_speaker = formatted_segments[-1]['speaker']
                current_speaker = segment['speaker']
                segment['speaker_change'] = prev_speaker != current_speaker
            else:
                segment['speaker_change'] = False
            
            # Add segment duration
            segment['duration'] = segment['end'] - segment['start']
            
            # Filter out very short segments (likely noise)
            if segment['duration'] > 0.1:  # Minimum 100ms
                formatted_segments.append(segment)
        
        # Merge consecutive segments from same speaker
        formatted_segments = self._merge_consecutive_speakers(formatted_segments)
        
        return formatted_segments
    
    def _merge_consecutive_speakers(self, segments):
        """Merge consecutive segments from the same speaker"""
        if not segments:
            return segments
        
        merged = [segments[0]]
        
        for segment in segments[1:]:
            last_segment = merged[-1]
            
            # Merge if same speaker and close in time (< 0.5s gap)
            time_gap = segment['start'] - last_segment['end']
            if (segment['speaker'] == last_segment['speaker'] and 
                time_gap < 0.5 and 
                time_gap > -0.1):  # Allow small overlaps
                
                # Merge segments
                last_segment['end'] = segment['end']
                last_segment['text'] += ' ' + segment['text']
                last_segment['duration'] = last_segment['end'] - last_segment['start']
            else:
                merged.append(segment)
        
        return merged
    
    def _analyze_speaker_patterns(self, segments):
        """Analyze speaker patterns and provide statistics"""
        if not segments:
            return {}
        
        speaker_stats = {}
        total_duration = 0
        
        for segment in segments:
            speaker = segment['speaker']
            duration = segment.get('duration', segment.get('end', 0) - segment.get('start', 0))
            
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {
                    'total_duration': 0,
                    'segment_count': 0,
                    'avg_segment_duration': 0,
                    'speaking_percentage': 0
                }
            
            speaker_stats[speaker]['total_duration'] += duration
            speaker_stats[speaker]['segment_count'] += 1
            total_duration += duration
        
        # Calculate percentages and averages
        for speaker, stats in speaker_stats.items():
            stats['avg_segment_duration'] = stats['total_duration'] / stats['segment_count']
            stats['speaking_percentage'] = (stats['total_duration'] / total_duration) * 100 if total_duration > 0 else 0
        
        return {
            'total_speakers': len(speaker_stats),
            'total_duration': total_duration,
            'speaker_breakdown': speaker_stats
        }
    
    def _preprocess_audio_for_diarization(self, audio_file_path: str, enable_diarization: bool):
        """Preprocess audio for better speaker diarization"""
        if not enable_diarization:
            return audio_file_path
        
        try:
            # For now, return original file
            # In production, you could add:
            # - Noise reduction
            # - Audio normalization
            # - Silence removal
            # - Channel separation (if stereo)
            
            logger.info("Audio preprocessing for diarization: Using original file")
            return audio_file_path
            
        except Exception as e:
            logger.warning(f"Audio preprocessing failed: {e}, using original file")
            return audio_file_path
    
    
    def transcribe_audio(self, audio_file_path: str, model_id: str = "saarika:v2.5", 
                        language: str = "unknown", enable_speaker_diarization: bool = True,
                        use_enhanced_processing: bool = True, max_retries: int = 3) -> Dict[str, Any]:
        """
        Transcribe audio using Sarvam AI SDK with enhanced processing
        
        Args:
            audio_file_path: Path to audio file
            model_id: Sarvam AI model ID
            language: Language code (unknown for auto-detection, hi-IN for Hindi, en-IN for English)
            enable_speaker_diarization: Whether to enable speaker diarization
            use_enhanced_processing: Whether to use enhanced audio processing and model selection
            max_retries: Maximum number of retry attempts for network operations
            
        Returns:
            Dict containing transcription results
        """
        try:
            start_time = time.time()
            
            # Input validation
            if not os.path.exists(audio_file_path):
                raise FileNotFoundError(f"Audio file not found: {audio_file_path}")
            
            # Check file size (Sarvam AI has limits)
            file_size_mb = os.path.getsize(audio_file_path) / (1024 * 1024)
            if file_size_mb > 100:  # 100MB limit
                raise ValueError(f"Audio file too large: {file_size_mb:.1f}MB (max 100MB)")
            
            # Audio preprocessing for better diarization
            processed_audio_path = self._preprocess_audio_for_diarization(
                audio_file_path, enable_speaker_diarization
            )
            model_parameters = {}
            
            if use_enhanced_processing:
                logger.info("Enhanced processing requested - Sarvam AI model will handle language mixing and overlapping speech automatically")
                # Note: Sarvam AI model handles language mixing and overlapping speech at the model level
                # No additional parameters needed as the model is optimized for these scenarios
            
            # Convert language code to proper format for Sarvam AI
            language_code = self.map_language_code(language)
            
            if language_code == "unknown":
                logger.info("Language unknown - Sarvam AI will auto-detect")
            elif language_code == language:
                logger.info(f"Using provided language code: {language_code}")
            else:
                logger.info(f"Mapped language '{language}' to Sarvam AI code: {language_code}")
            
            logger.info(f"Starting Sarvam AI transcription with SDK")
            logger.info(f"Audio file: {processed_audio_path}")
            logger.info(f"Model: {model_id}")
            logger.info(f"Language: {language_code}")
            logger.info(f"Diarization: {enable_speaker_diarization}")
            logger.info(f"Enhanced processing: {use_enhanced_processing}")
            
            # Create batch job with supported parameters only
            job_params = {
                'model': model_id,
                'language_code': language_code,
                'with_diarization': enable_speaker_diarization,
                'with_timestamps': True
            }
            
            # Enhanced diarization parameters
            if enable_speaker_diarization:
                # Let Sarvam AI auto-detect speakers (most accurate)
                # Note: Sarvam AI handles diarization automatically with with_diarization=True
                logger.info("Speaker diarization enabled - Sarvam AI will auto-detect speakers")
            
            logger.info(f"Job parameters: {job_params}")
            
            # Add num_speakers if diarization is enabled (this is a supported parameter)
            # if enable_speaker_diarization:
            #     job_params['num_speakers'] = "unknown"  # Let Sarvam AI auto-detect speakers
            
            job = self.client.speech_to_text_job.create_job(**job_params)
            
            logger.info(f"Created job: {job._job_id}")
            
            # Upload enhanced audio file to job with retry logic
            upload_retries = max_retries
            upload_success = False
            
            for upload_attempt in range(upload_retries):
                try:
                    logger.info(f"Uploading audio file (attempt {upload_attempt + 1}/{upload_retries})...")
                    job.upload_files(file_paths=[processed_audio_path], timeout=120.0)
                    upload_success = True
                    logger.info("Audio file uploaded successfully")
                    break
                except Exception as e:
                    logger.warning(f"Upload attempt {upload_attempt + 1} failed: {e}")
                    if upload_attempt < upload_retries - 1:
                        logger.info(f"Retrying upload in 20 seconds...")
                        time.sleep(20)
                    else:
                        logger.error(f"All {upload_retries} upload attempts failed")
                        raise Exception(f"Failed to upload audio file after {upload_retries} attempts: {e}")
            
            if not upload_success:
                raise Exception("Upload failed after all retry attempts")
            
            # Start the job
            job.start()
            logger.info("Job started")
            
            # Wait for completion with retry logic
            logger.info("Waiting for transcription to complete...")
            wait_retries = max_retries
            retry_count = 0
            
            while retry_count < wait_retries:
                try:
                    job.wait_until_complete(poll_interval=10, timeout=300)  # Reduced timeout to 5 minutes
                    break  # Success, exit retry loop
                except Exception as e:
                    retry_count += 1
                    logger.warning(f"Transcription wait attempt {retry_count} failed: {e}")
                    
                    if retry_count < wait_retries:
                        logger.info(f"Retrying transcription wait in 30 seconds... (attempt {retry_count + 1}/{wait_retries})")
                        time.sleep(30)  # Wait before retry
                    else:
                        logger.error(f"All {wait_retries} transcription wait attempts failed")
                        raise Exception(f"Transcription failed after {wait_retries} retries: {e}")
            
            if job.is_failed():
                error_msg = "Job failed - check Sarvam AI dashboard for details"
                logger.error(error_msg)
                return {
                    "transcription": f"Sarvam AI job failed: {error_msg}",
                    "segments": [],
                    "language": language_code,
                    "time": time.time() - start_time,
                    "words": 0,
                    "chars": 0,
                    "success": False,
                    "model": "sarvam_ai",
                    "model_id": model_id,
                    "error": error_msg
                }
            
            logger.info("Transcription completed successfully")
            
            # Download results to temporary directory with retry logic
            output_dir = tempfile.mkdtemp(prefix="sarvam_batch_")
            download_retries = max_retries
            download_success = False
            
            for download_attempt in range(download_retries):
                try:
                    logger.info(f"Downloading results (attempt {download_attempt + 1}/{download_retries})...")
                    job.download_outputs(output_dir=output_dir)
                    download_success = True
                    break
                except Exception as e:
                    logger.warning(f"Download attempt {download_attempt + 1} failed: {e}")
                    if download_attempt < download_retries - 1:
                        logger.info(f"Retrying download in 15 seconds...")
                        time.sleep(15)
                    else:
                        logger.error(f"All {download_retries} download attempts failed")
                        raise Exception(f"Failed to download results after {download_retries} attempts: {e}")
            
            if not download_success:
                raise Exception("Download failed after all retry attempts")
            
            # Read the result file
            result_files = list(Path(output_dir).glob("*.json"))
            if not result_files:
                raise Exception("No result files found in output directory")
            
            with open(result_files[0], 'r', encoding='utf-8') as f:
                results = json.load(f)
            
            logger.info(f"Results loaded from: {result_files[0]}")
            
            # Parse the results
            transcription_text = results.get('transcript', '')
            detected_language = results.get('language_code', language_code)
            
            # Convert Sarvam segments to WhisperX format
            formatted_segments = []
            if enable_speaker_diarization and 'diarized_transcript' in results:
                entries = results['diarized_transcript'].get('entries', [])
                
                # Use original Sarvam AI segments without enhancement
                formatted_segments = []
                for entry in entries:
                    start_time = entry.get('start_time_seconds', 0.0)
                    end_time = entry.get('end_time_seconds', 0.0)
                    formatted_segments.append({
                        'start': start_time,
                        'end': end_time,
                        'text': entry.get('transcript', ''),
                        'speaker': entry.get('speaker_id', 'SPEAKER_00'),
                        'duration': end_time - start_time
                    })
                
                # Add speaker statistics
                speaker_stats = self._analyze_speaker_patterns(formatted_segments)
                logger.info(f"Speaker analysis: {speaker_stats}")
                
            else:
                # No speaker diarization - segments will be empty
                # The transcription text is available in the main result
                formatted_segments = []
            
            processing_time = time.time() - start_time
            
            # Clean up temporary directory
            shutil.rmtree(output_dir, ignore_errors=True)
            
            # Return clean results without problematic post-processing
            result = {
                "transcription": transcription_text,
                "segments": formatted_segments,
                "language": detected_language,
                "time": processing_time,
                "words": len(transcription_text.split()),
                "chars": len(transcription_text),
                "success": True,
                "model": "sarvam_ai",
                "model_id": model_id,
                "raw_response": results,
                "speaker_analysis": self._analyze_speaker_patterns(formatted_segments) if enable_speaker_diarization else {}
            }
            
            logger.info("Transcription completed successfully")
            return result
                
        except Exception as e:
            logger.error(f"Sarvam AI transcription failed: {e}")
            return {
                "transcription": f"Sarvam AI error: {str(e)}",
                "segments": [],
                "language": language,
                "time": time.time() - start_time if 'start_time' in locals() else 0,
                "words": 0,
                "chars": 0,
                "success": False,
                "model": "sarvam_ai",
                "model_id": model_id,
                "error": str(e)
            }
    
    def batch_transcribe(self, audio_files: list, model_id: str = "saarika:v2.5", 
                        language: str = "unknown") -> Dict[str, Any]:
        """
        Batch transcribe multiple audio files
        
        Args:
            audio_files: List of audio file paths
            model_id: Sarvam AI model ID
            language: Language code
            
        Returns:
            Dict containing batch transcription results
        """
        results = []
        successful_count = 0
        
        for audio_file in audio_files:
            logger.info(f"Transcribing {audio_file} with Sarvam AI")
            result = self.transcribe_audio(audio_file, model_id, language)
            results.append(result)
            
            if result["success"]:
                successful_count += 1
        
        return {
            "batch_results": results,
            "total_files": len(audio_files),
            "successful_count": successful_count,
            "failed_count": len(audio_files) - successful_count,
            "model": "sarvam_ai",
            "model_id": model_id
        }

def transcribe_with_sarvam(model_config: Dict[str, Any], audio_path: str) -> Dict[str, Any]:
    """
    Transcribe audio using Sarvam AI (compatible with existing interface)
    
    Args:
        model_config: Model configuration dict
        audio_path: Path to audio file
        
    Returns:
        Dict containing transcription results
    """
    try:
        # Initialize Sarvam AI client
        client = SarvamAIClient()
        
        # Get model ID from config
        model_id = model_config.get("model_id", "saarika:v2.5")
        
        # Get retry configuration from environment
        max_retries = int(os.getenv("SARVAM_MAX_RETRIES", "3"))
        
        # Transcribe the audio with full features enabled
        result = client.transcribe_audio(
            audio_path, 
            model_id=model_id,
            language="unknown",  # Auto-detect language
            enable_speaker_diarization=True,  # Now enabled with SDK
            max_retries=max_retries  # Use configurable retry count
        )
        
        logger.info(f"Sarvam AI transcription completed in {result['time']:.2f}s")
        return result
        
    except Exception as e:
        logger.error(f"Sarvam AI transcription failed: {e}")
        return {
            "transcription": f"Sarvam AI error: {str(e)}",
            "segments": [],
            "language": "unknown",  
            "time": 0,
            "words": 0,
            "chars": 0,
            "success": False,
            "model": "sarvam_ai",
            "model_id": model_config.get("model_id", "saarika:v2.5"),
            "error": str(e)
        }