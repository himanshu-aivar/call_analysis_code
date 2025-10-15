"""
Helper functions for Ensemble Whisper transcription
"""

import os
import re
import logging
import shutil
import time
import torch
import librosa
import json
from typing import List, Dict, Any, Tuple, Optional
from difflib import SequenceMatcher
import unicodedata
from collections import Counter

# Import audio processing
from audio_process import validate_audio_file, validate_audio_quality

# Import model configuration and Sarvam integration
from model_config import get_model_config
from sarvam_integration import transcribe_with_sarvam

logger = logging.getLogger(__name__)

# Configuration
CACHE_DIR = "/app/cache"
MODELS_DIR = "/app/models"

# Get model configuration
model_config = get_model_config()

# Legacy model configurations (kept for backward compatibility)
ENSEMBLE_MODELS = {
    "whisperx": "large-v3",
   # "ai4bharat": "ai4bharat/indicwav2vec-hindi",
   # "theainerd": "theainerd/Wav2Vec2-large-xlsr-hindi"
}

# Tokens (retrieved from AWS Secrets Manager)
def get_hf_token():
    """Retrieve HF token from AWS Secrets Manager"""
    try:
        import boto3
        import json
        
        # Get secret name from environment
        secret_name = os.getenv("HF_TOKEN_SECRET_NAME")
        if not secret_name:
            raise ValueError("HF_TOKEN_SECRET_NAME environment variable is required")
        
        # Create Secrets Manager client
        secrets_client = boto3.client('secretsmanager')
        
        # Get the secret value
        response = secrets_client.get_secret_value(SecretId=secret_name)
        
        # Parse the secret string (assuming it's stored as plain text)
        secret_string = response['SecretString']
        
        # If it's JSON, parse it; otherwise use as-is
        try:
            secret_data = json.loads(secret_string)
            return secret_data.get('hf_token', secret_data.get('token', secret_string))
        except json.JSONDecodeError:
            # If not JSON, use the string directly
            return secret_string
            
    except Exception as e:
        logger.error(f"Failed to retrieve HF token from Secrets Manager: {e}")
        raise ValueError(f"Failed to retrieve HF token from Secrets Manager: {e}. Ensure the secret exists and IAM permissions are correct.")

# Get HF token
try:
    HF_TOKEN = get_hf_token()
    logger.info("✅ HF token successfully retrieved")
except Exception as e:
    logger.error(f"❌ Failed to get HF token: {e}")
    HF_TOKEN = None

def cleanup(temp_path: str) -> None:
    """Clean up temporary files"""
    try:
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)
            logger.info(f"Cleaned up temporary directory: {temp_path}")
    except Exception as e:
        logger.warning(f"Failed to cleanup {temp_path}: {e}")

def load_ensemble_models(hf_token: str = None) -> Dict:
    """Load all ensemble models based on configuration"""
    models = {}
    
    # Validate environment for the active model
    if not model_config.validate_environment():
        logger.error("Environment validation failed for active model")
        raise ValueError("Environment validation failed")

    try:
        # Get active model configuration
        active_model = model_config.active_model
        model_info = model_config.get_model_info()
        
        logger.info(f"Loading models for active configuration: {active_model}")
        logger.info(f"Model info: {model_info}")

        if active_model == "sarvam_ai":
            # For Sarvam AI, we don't need to load models locally
            # Just return the configuration
            models["sarvam_ai"] = model_info
            logger.info("Sarvam AI configuration loaded (no local model loading required)")
            return models

        # For other models (WhisperX, etc.), continue with existing logic
        # Initialize device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")

        # Load WhisperX model with exact parameters from your code
        logger.info("Loading WhisperX model...")
        import whisperx

        asr_options = {
            "beam_size": 5,
            "best_of": 5,
            "patience": 1,
            "length_penalty": 1,
            "repetition_penalty": 1.02,
            "no_repeat_ngram_size": 3,
            "temperatures": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.6,
            "condition_on_previous_text": True,
            "prompt_reset_on_temperature": 0.5,
            "initial_prompt": None,
            "suppress_blank": True,
            "suppress_tokens": [-1],
            "without_timestamps": False,
            "word_timestamps": True,
            "max_initial_timestamp": 1.0,
            "hallucination_silence_threshold": 2.0,
        }

        device_str = "cuda" if device.type == "cuda" else "cpu"
        compute_type = "float16" if device.type == "cuda" else "float32"

        models["whisperx"] = whisperx.load_model(
            ENSEMBLE_MODELS["whisperx"],
            device_str,  # Pass as string
            compute_type=compute_type,
            download_root=CACHE_DIR,
            asr_options=asr_options
        )
        logger.info("✅ WhisperX model loaded")

        # Set other models to None since we're only using WhisperX
        models["ai4bharat"] = None
        models["theainerd"] = None
        logger.info("✅ Skipped loading Wav2Vec2 models - using WhisperX only")

        return models

    except Exception as e:
        logger.error(f"Failed to load ensemble models: {e}")
        raise

def transcribe_with_whisperx(model, audio_path: str) -> Dict:
    """Transcribe with WhisperX including speaker diarization"""
    if not model:
        return {
            "transcription": "WhisperX not available",
            "segments": [], "language": "unknown", "time": 0,
            "words": 0, "chars": 0, "success": False, "model": "whisperx"
        }

    try:
        import whisperx

        start_time = time.time()

        # Load and transcribe
        audio = whisperx.load_audio(audio_path)
        batch_size = 32
        
        result = model.transcribe(
            audio,  # Use original audio without padding
            batch_size=batch_size, 
            chunk_size=8
        )

        # Alignment - use original audio for alignment
        if result.get("language"):
            try:
                device_str = "cuda" if torch.cuda.is_available() else "cpu"
                model_a, metadata = whisperx.load_align_model(
                    language_code=result["language"], device=device_str
                )
                # Use original audio for alignment to match transcription timestamps
                result = whisperx.align(
                    result["segments"], model_a, metadata, audio,
                    device_str, return_char_alignments=False
                )
                del model_a  # Free memory
            except Exception as e:
                logger.warning(f"Alignment failed: {e}")
                pass  # Skip alignment if it fails

        # Speaker diarization with improved error handling
        try:
            if not HF_TOKEN:
                logger.warning("No HF token available, skipping speaker diarization")
                # Add default speaker labels to segments
                for segment in result.get("segments", []):
                    if "speaker" not in segment:
                        segment["speaker"] = "SPEAKER_00"  # Default to first speaker
            else:
                device_str = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info("Starting speaker diarization...")
                
                # Use original audio for diarization to match alignment and transcription
                diarize_model = whisperx.diarize.DiarizationPipeline(
                    model_name="pyannote/speaker-diarization-3.1",
                    use_auth_token=HF_TOKEN,
                    device=device_str
                )
                diarize_segments = diarize_model(audio, min_speakers=2)
                result = whisperx.assign_word_speakers(diarize_segments, result)
                logger.info("Speaker diarization completed successfully")
        except Exception as e:
            logger.warning(f"Speaker diarization failed: {e}")
            # Add default speaker labels to segments when diarization fails
            for segment in result.get("segments", []):
                if "speaker" not in segment:
                    segment["speaker"] = "SPEAKER_00"  # Default to first speaker
            logger.info("Added default speaker labels to segments")

        # Extract text
        full_text = " ".join([seg.get("text", "") for seg in result.get("segments", [])])

        processing_time = time.time() - start_time

        return {
            "transcription": full_text.strip(),
            "segments": result.get("segments", []),
            "language": result.get("language", "unknown"),
            "time": processing_time,
            "words": len(full_text.split()),
            "chars": len(full_text),
            "success": True,
            "model": "whisperx"
        }

    except Exception as e:
        return {
            "transcription": f"WhisperX Error: {e}",
            "segments": [],
            "language": "unknown",
            "time": 0,
            "words": 0,
            "chars": 0,
            "success": False,
            "model": "whisperx"
        }

def transcribe_with_wav2vec(model_info: Dict, audio_path: str, model_name: str) -> Dict:
    """Transcribe with Wav2Vec2 model"""
    if not model_info:
        return {
            "transcription": f"{model_name} not available",
            "time": 0, "words": 0, "chars": 0,
            "success": False, "model": model_name
        }

    try:
        start_time = time.time()

        model = model_info["model"]
        processor = model_info["processor"]
        device = next(model.parameters()).device

        # Load audio at 16kHz
        speech, sr = librosa.load(audio_path, sr=16000)

        # Process in chunks for batching
        chunk_length = 16000 * 30  # 30-second chunks
        transcriptions = []

        for i in range(0, len(speech), chunk_length):
            chunk = speech[i:i + chunk_length]

            inputs = processor(
                chunk, sampling_rate=16000, return_tensors="pt", padding=True
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}

            with torch.no_grad():
                if device.type == "cuda":
                    with torch.amp.autocast('cuda'):
                        logits = model(**inputs).logits
                else:
                    logits = model(**inputs).logits

            predicted_ids = torch.argmax(logits, dim=-1)
            chunk_transcription = processor.batch_decode(predicted_ids)[0].strip()
            transcriptions.append(chunk_transcription)

        full_transcription = " ".join(transcriptions).strip()
        processing_time = time.time() - start_time

        # Cleanup
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "transcription": full_transcription,
            "time": processing_time,
            "words": len(full_transcription.split()),
            "chars": len(full_transcription),
            "success": True,
            "model": model_name
        }

    except Exception as e:
        return {
            "transcription": f"{model_name} Error: {e}",
            "time": 0, "words": 0, "chars": 0,
            "success": False, "model": model_name
        }

def transcribe_with_ensemble(audio_path: str, call_id: str, ensemble_models: Dict) -> Dict:
    """Run transcription based on active model configuration - Sarvam or WhsiperX only"""
    active_model = model_config.active_model
    logger.info(f"Running transcription with active model: {active_model}")
    
    if active_model == "sarvam_ai":
        # Use improved diarization system instead of basic Sarvam AI
        logger.info("Running improved multi-strategy diarization...")
        
        try:
            from improved_diarization import improve_diarization_accuracy
            
            # Get HF token for WhisperX fallback
            hf_token = HF_TOKEN if 'HF_TOKEN' in globals() else None
            
            # Run improved diarization
            improved_result = improve_diarization_accuracy(audio_path, hf_token)
            
            if improved_result.get("success"):
                logger.info(f"Improved diarization succeeded with strategy: {improved_result.get('strategy')} "
                           f"and confidence: {improved_result.get('confidence', 0):.2f}")
                
                # Prepare final output using improved diarization result
                final_output = {
                    "call_id": call_id,
                    "ensemble_transcription": improved_result["transcription"],
                    "confidence": improved_result.get("confidence", 0.0),
                    "strategy": f"improved_diarization_{improved_result.get('strategy')}",
                    "language": improved_result.get("language", "hi"),
                    "stats": {
                        "total_models": 1,
                        "successful_models": 1,
                        "final_words": len(improved_result["transcription"].split()),
                        "final_chars": len(improved_result["transcription"])
                    },
                    "processing_summary": {
                        "improved_diarization": {
                            "success": True,
                            "strategy": improved_result.get("strategy"),
                            "confidence": improved_result.get("confidence", 0.0),
                            "attempted_strategies": improved_result.get("attempted_strategies", []),
                            "language": improved_result.get("language", "hi"),
                            "processing_time": 0  # TODO: Add timing
                        }
                    },
                    "individual_transcriptions": {
                        "improved_diarization": improved_result["transcription"]
                    },
                    "sarvam_segments": improved_result.get("segments", []),
                    "diarization_metadata": {
                        "audio_characteristics": improved_result.get("audio_characteristics", {}),
                        "all_results": improved_result.get("all_results", {}),
                        "llm_corrected": improved_result.get("llm_corrected", False)
                    }
                }
                
                return final_output
            
            else:
                logger.warning(f"Improved diarization failed: {improved_result.get('reason')}, falling back to basic Sarvam AI")
                # Fallback to original Sarvam AI
                sarvam_result = transcribe_with_sarvam(ensemble_models["sarvam_ai"], audio_path)
                
        except Exception as e:
            logger.error(f"Improved diarization system failed: {e}, falling back to basic Sarvam AI")
            # Fallback to original Sarvam AI
            sarvam_result = transcribe_with_sarvam(ensemble_models["sarvam_ai"], audio_path)
        
        # Fallback: Use basic Sarvam AI for transcription
        logger.info("Running basic Sarvam AI transcription...")
        sarvam_result = transcribe_with_sarvam(ensemble_models["sarvam_ai"], audio_path)
        
        # Prepare final output using Sarvam AI result
        final_output = {
            "call_id": call_id,
            "ensemble_transcription": sarvam_result["transcription"],
            "confidence": 1.0 if sarvam_result["success"] else 0.0,
            "strategy": "sarvam_ai_fallback",
            "language": sarvam_result.get("language", "hi"),
            "stats": {
                "total_models": 1,
                "successful_models": 1 if sarvam_result["success"] else 0,
                "final_words": sarvam_result.get("words", 0),
                "final_chars": sarvam_result.get("chars", 0)
            },
            "processing_summary": {
                "sarvam_ai": {
                    "success": sarvam_result["success"],
                    "language": sarvam_result.get("language", "hi"),
                    "processing_time": sarvam_result.get("time", 0)
                }
            },
            "individual_transcriptions": {
                "sarvam_ai": sarvam_result["transcription"]
            },
            "sarvam_segments": sarvam_result.get("segments", [])
        }
        
        return final_output
    
    else:
        # Use WhisperX for transcription (existing logic)
        logger.info("Running WhisperX...")
        whisperx_result = transcribe_with_whisperx(ensemble_models["whisperx"], audio_path)

    # Prepare final output using WhisperX result directly
    final_output = {
        "call_id": call_id,
        "ensemble_transcription": whisperx_result["transcription"],
        "confidence": 1.0 if whisperx_result["success"] else 0.0,
        "strategy": "whisperx_only",
        "language": whisperx_result.get("language", "unknown"),
        "stats": {
            "total_models": 1,
            "successful_models": 1 if whisperx_result["success"] else 0,
            "final_words": whisperx_result.get("words", 0),
            "final_chars": whisperx_result.get("chars", 0)
        },
        "processing_summary": {
            "whisperx": {
                "success": whisperx_result["success"],
                "language": whisperx_result.get("language", "unknown"),
                "processing_time": whisperx_result["time"]
            }
        }
    }

    # Include individual results
    final_output["individual_transcriptions"] = {
        "whisperx": whisperx_result["transcription"]
    }
    final_output["detailed_results"] = [whisperx_result]

    # Include WhisperX segments if available
    if whisperx_result["success"] and whisperx_result.get("segments"):
        final_output["whisperx_segments"] = whisperx_result["segments"]

    return final_output

class AdvancedHindiTextMerger:
    """Advanced text merger for Hindi transcriptions with intelligent deduplication"""

    def __init__(self):
        # Common filler words and artifacts to filter out
        self.filler_words = {
            'ये', 'वो', 'तो', 'है', 'हैं', 'का', 'के', 'की', 'में', 'से', 'को', 'पर',
            'और', 'या', 'भी', 'ही', 'तक', 'जो', 'कि', 'अभी', 'यहाँ', 'वहाँ',
            'सब्सक्राइब', 'करें'  # Common artifacts
        }

        # Patterns to clean
        self.noise_patterns = [
            r'\bसब्सक्राइब करें\b',  # Subscribe artifacts
            r'\b[a-zA-Z]{1,2}\b',   # Single/double English letters
            r'\b\d+\s*[a-zA-Z]*\b', # Numbers with optional letters
            r'[।!?]{2,}',           # Multiple punctuation
            r'\s+',                 # Multiple spaces
        ]

    def normalize_text(self, text: str) -> str:
        """Normalize Hindi text for better comparison"""
        if not text:
            return ""

        # Normalize Unicode (important for Devanagari)
        text = unicodedata.normalize('NFC', text)

        # Remove noise patterns
        for pattern in self.noise_patterns:
            if pattern == r'\s+':
                text = re.sub(pattern, ' ', text)
            else:
                text = re.sub(pattern, '', text)

        # Clean extra whitespace
        text = ' '.join(text.split())

        return text.strip()

    def get_word_similarity(self, word1: str, word2: str) -> float:
        """Calculate similarity between two Hindi words"""
        if not word1 or not word2:
            return 0.0

        # Exact match
        if word1 == word2:
            return 1.0

        # Character-level similarity for Hindi words
        return SequenceMatcher(None, word1, word2).ratio()

    def extract_phrases(self, text: str, min_length: int = 3) -> List[str]:
        """Extract meaningful phrases from text"""
        words = text.split()
        phrases = []

        # Extract phrases of different lengths
        for length in range(min_length, min(len(words) + 1, 8)):  # Up to 7 words
            for i in range(len(words) - length + 1):
                phrase = ' '.join(words[i:i + length])
                if len(phrase) > 10:  # Minimum phrase length
                    phrases.append(phrase)

        return phrases

    def find_common_phrases(self, texts: List[str], min_models: int = 2) -> List[str]:
        """Find phrases that appear in multiple models"""
        all_phrases = []

        for text in texts:
            phrases = self.extract_phrases(text)
            all_phrases.extend(phrases)

        # Count phrase frequencies
        phrase_counts = Counter(all_phrases)

        # Keep phrases that appear in at least min_models
        common_phrases = [
            phrase for phrase, count in phrase_counts.items()
            if count >= min_models
        ]

        # Sort by frequency and length
        common_phrases.sort(key=lambda x: (phrase_counts[x], len(x)), reverse=True)

        return common_phrases[:20]  # Top 20 common phrases

    def merge_by_word_voting(self, texts: List[str]) -> str:
        """Merge texts using word-level voting"""
        all_words = []
        for text in texts:
            words = self.normalize_text(text).split()
            all_words.extend(words)

        # Count word frequencies
        word_counts = Counter(all_words)

        # Filter out very rare words and filler words
        threshold = max(1, len(texts) // 2)  # Words must appear in at least half the models

        selected_words = []
        for word, count in word_counts.items():
            if (count >= threshold and
                word not in self.filler_words and
                len(word) > 1):
                selected_words.append(word)

        return ' '.join(selected_words)

    def merge_by_longest_common_subsequence(self, texts: List[str]) -> str:
        """Find longest common subsequences across texts"""
        if len(texts) < 2:
            return texts[0] if texts else ""

        # Start with first two texts
        def lcs_words(text1: str, text2: str) -> List[str]:
            words1 = text1.split()
            words2 = text2.split()

            # Dynamic programming for LCS
            m, n = len(words1), len(words2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]

            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if self.get_word_similarity(words1[i-1], words2[j-1]) > 0.8:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])

            # Reconstruct LCS
            result = []
            i, j = m, n
            while i > 0 and j > 0:
                if self.get_word_similarity(words1[i-1], words2[j-1]) > 0.8:
                    result.append(words1[i-1])
                    i -= 1
                    j -= 1
                elif dp[i-1][j] > dp[i][j-1]:
                    i -= 1
                else:
                    j -= 1

            return list(reversed(result))

        # Find LCS across all texts
        common_words = lcs_words(texts[0], texts[1])
        for i in range(2, len(texts)):
            common_seq = ' '.join(common_words)
            common_words = lcs_words(common_seq, texts[i])

        return ' '.join(common_words)

    def smart_sequence_merge(self, texts: List[str]) -> str:
        """Intelligently merge sequences by finding the best parts from each"""
        normalized_texts = [self.normalize_text(text) for text in texts]

        # Find common phrases
        common_phrases = self.find_common_phrases(normalized_texts)

        # Build merged text using common phrases as anchors
        merged_parts = []
        used_phrases = set()

        for phrase in common_phrases:
            if phrase not in used_phrases:
                # Check if this phrase overlaps with already used phrases
                overlap = False
                for used in used_phrases:
                    if (phrase in used or used in phrase or
                        self.get_word_similarity(phrase, used) > 0.7):
                        overlap = True
                        break

                if not overlap:
                    merged_parts.append(phrase)
                    used_phrases.add(phrase)

        # If we have good common phrases, use them
        if merged_parts:
            return ' '.join(merged_parts)

        # Fallback to word voting
        return self.merge_by_word_voting(normalized_texts)

    def advanced_ensemble_merge(self, transcriptions: Dict[str, str]) -> Dict:
        """Advanced merging with multiple strategies and quality scoring"""
        # Extract successful transcriptions
        valid_texts = []
        model_names = []

        for model, text in transcriptions.items():
            if text and len(text.strip()) > 10:  # Minimum length check
                clean_text = self.normalize_text(text)
                if clean_text:
                    valid_texts.append(clean_text)
                    model_names.append(model)

        if not valid_texts:
            return {
                "final_transcription": "",
                "strategy": "no_valid_input",
                "confidence": 0.0,
                "individual_results": transcriptions
            }

        if len(valid_texts) == 1:
            return {
                "final_transcription": valid_texts[0],
                "strategy": f"single_valid_{model_names[0]}",
                "confidence": 1.0,
                "individual_results": transcriptions
            }

        # Try different merging strategies
        strategies = {}

        # Strategy 1: Smart sequence merge
        strategies["smart_sequence"] = self.smart_sequence_merge(valid_texts)

        # Strategy 2: Word voting
        strategies["word_voting"] = self.merge_by_word_voting(valid_texts)

        # Strategy 3: Longest text (as fallback)
        longest_text = max(valid_texts, key=len)
        strategies["longest_text"] = longest_text

        # Strategy 4: LCS-based merge
        strategies["lcs_merge"] = self.merge_by_longest_common_subsequence(valid_texts)

        # Evaluate strategies
        strategy_scores = {}
        for name, result in strategies.items():
            if result:
                # Score based on length, word count, and coverage
                word_count = len(result.split())
                char_count = len(result)

                # Penalize very short or very long results
                length_score = min(1.0, word_count / 50) * (1 - min(0.5, max(0, word_count - 200) / 200))

                # Check coverage against original texts
                coverage_scores = []
                for orig_text in valid_texts:
                    coverage = SequenceMatcher(None, result, orig_text).ratio()
                    coverage_scores.append(coverage)

                avg_coverage = sum(coverage_scores) / len(coverage_scores)

                strategy_scores[name] = length_score * 0.3 + avg_coverage * 0.7
            else:
                strategy_scores[name] = 0.0

        # Select best strategy
        best_strategy = max(strategy_scores, key=strategy_scores.get)
        best_result = strategies[best_strategy]
        confidence = strategy_scores[best_strategy]

        # Final cleanup
        final_text = self.normalize_text(best_result)

        return {
            "final_transcription": final_text,
            "strategy": best_strategy,
            "confidence": confidence,
            "strategy_results": strategies,
            "strategy_scores": strategy_scores,
            "individual_results": transcriptions,
            "stats": {
                "final_words": len(final_text.split()),
                "final_chars": len(final_text),
                "input_models": len(valid_texts),
                "valid_inputs": model_names
            }
        }

def merge_ensemble_results(results: List[Dict]) -> Dict:
    """Simple merging for single model (WhisperX only)"""
    successful_results = [r for r in results if r["success"]]

    if not successful_results:
        return {
            "final_transcription": "All models failed",
            "strategy": "error",
            "confidence": 0.0,
            "model_results": results
        }

    # For single model, return the result directly
    if len(successful_results) == 1:
        result = successful_results[0]
        return {
            "final_transcription": result["transcription"],
            "strategy": f"single_model_{result['model']}",
            "confidence": 1.0,
            "individual_results": {result["model"]: result["transcription"]},
            "model_results": results,
            "stats": {
                "total_models": len(results),
                "successful_models": 1,
                "final_words": result.get("words", 0),
                "final_chars": result.get("chars", 0)
            }
        }

    # Fallback for multiple models (shouldn't happen with current setup)
    return {
        "final_transcription": "Unexpected multiple models",
        "strategy": "error",
        "confidence": 0.0,
        "model_results": results
    }

