#!/usr/bin/env python3
"""
Improved Diarization System with Multiple Strategies
Combines channel-based, energy-based, and ML-based approaches for better accuracy
"""

import os
import logging
import numpy as np
import json
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import tempfile

# Import existing modules
from audio_process import (
    load_stereo_audio, separate_channels_by_energy, 
    analyze_channel_dominance, validate_stereo_audio
)
from sarvam_integration import SarvamAIClient
from helpers import transcribe_with_whisperx

logger = logging.getLogger(__name__)

class ImprovedDiarizationSystem:
    """
    Multi-strategy diarization system that combines:
    1. Channel-based separation (for stereo recordings)
    2. Energy-based speaker detection
    3. ML-based diarization (Sarvam AI + WhisperX)
    4. LLM-based post-correction
    5. Confidence scoring and strategy selection
    """
    
    def __init__(self, hf_token: str = None):
        self.hf_token = hf_token
        self.sarvam_client = SarvamAIClient()
        
    def analyze_audio_characteristics(self, audio_path: str) -> Dict[str, Any]:
        """Analyze audio to determine best diarization strategy"""
        try:
            # Check if stereo
            stereo_validation = validate_stereo_audio(audio_path)
            
            # Load audio for analysis
            try:
                import librosa
                y, sr = librosa.load(audio_path, sr=16000, mono=False)
                
                is_stereo = y.ndim == 2 and y.shape[0] >= 2
                duration = len(y[0] if is_stereo else y) / sr
                
                if is_stereo:
                    left_energy = np.mean(y[0] ** 2)
                    right_energy = np.mean(y[1] ** 2)
                    energy_ratio = max(left_energy, right_energy) / (min(left_energy, right_energy) + 1e-10)
                    cross_correlation = np.corrcoef(y[0], y[1])[0, 1]
                else:
                    energy_ratio = 1.0
                    cross_correlation = 1.0
                    
            except Exception as e:
                logger.warning(f"Audio analysis failed: {e}")
                is_stereo = False
                duration = 0
                energy_ratio = 1.0
                cross_correlation = 1.0
            
            characteristics = {
                "is_stereo": is_stereo,
                "duration": duration,
                "energy_ratio": energy_ratio,
                "cross_correlation": cross_correlation,
                "stereo_validation": stereo_validation,
                "recommended_strategies": []
            }
            
            # Recommend strategies based on characteristics
            if is_stereo and energy_ratio > 1.5 and cross_correlation < 0.8:
                characteristics["recommended_strategies"].append("channel_based")
                characteristics["confidence"] = "high"
            elif is_stereo and energy_ratio > 1.2:
                characteristics["recommended_strategies"].append("energy_based")
                characteristics["confidence"] = "medium"
            
            characteristics["recommended_strategies"].extend(["sarvam_ai", "whisperx", "llm_correction"])
            
            logger.info(f"Audio characteristics: stereo={is_stereo}, ratio={energy_ratio:.2f}, correlation={cross_correlation:.3f}")
            return characteristics
            
        except Exception as e:
            logger.error(f"Failed to analyze audio characteristics: {e}")
            return {
                "is_stereo": False,
                "duration": 0,
                "recommended_strategies": ["sarvam_ai", "whisperx"],
                "confidence": "low"
            }
    
    def channel_based_diarization(self, audio_path: str) -> Dict[str, Any]:
        """Strategy 1: Channel-based diarization for stereo recordings"""
        try:
            logger.info("Attempting channel-based diarization...")
            
            # Validate stereo audio
            validation = validate_stereo_audio(audio_path)
            if not validation.get("is_stereo", False):
                return {"success": False, "reason": "Not stereo audio"}
            
            # Separate channels
            channels = separate_channels_by_energy(audio_path)
            
            # Create temporary files for each channel
            temp_dir = tempfile.mkdtemp(prefix="channel_diarization_")
            channel_files = {}
            
            try:
                import soundfile as sf
                
                for speaker, audio_data in channels.items():
                    channel_file = os.path.join(temp_dir, f"{speaker}_channel.wav")
                    sf.write(channel_file, audio_data, 16000)
                    channel_files[speaker] = channel_file
                
                # Transcribe each channel separately using Sarvam AI
                transcriptions = {}
                for speaker, channel_file in channel_files.items():
                    logger.info(f"Transcribing {speaker} channel...")
                    result = self.sarvam_client.transcribe_audio(
                        channel_file,
                        enable_speaker_diarization=False,  # No need for diarization on single channel
                        language="unknown"
                    )
                    
                    if result["success"]:
                        # Create segments with proper speaker labels
                        segments = []
                        if result.get("segments"):
                            for segment in result["segments"]:
                                segment["speaker"] = speaker.title()  # "agent" -> "Agent"
                                segments.append(segment)
                        else:
                            # Create single segment from full transcription
                            segments = [{
                                "start": 0,
                                "end": 60,  # Placeholder
                                "text": result["transcription"],
                                "speaker": speaker.title()
                            }]
                        
                        transcriptions[speaker] = {
                            "transcription": result["transcription"],
                            "segments": segments,
                            "success": True
                        }
                    else:
                        transcriptions[speaker] = {"success": False, "error": result.get("error", "Unknown")}
                
                # Merge transcriptions
                if all(t.get("success", False) for t in transcriptions.values()):
                    all_segments = []
                    for speaker_data in transcriptions.values():
                        all_segments.extend(speaker_data["segments"])
                    
                    # Sort by start time
                    all_segments.sort(key=lambda x: x.get("start", 0))
                    
                    full_transcription = " ".join([seg.get("text", "") for seg in all_segments])
                    
                    return {
                        "success": True,
                        "strategy": "channel_based",
                        "transcription": full_transcription,
                        "segments": all_segments,
                        "confidence": 0.9,
                        "individual_transcriptions": transcriptions,
                        "channel_validation": validation
                    }
                else:
                    return {"success": False, "reason": "Channel transcription failed"}
                    
            finally:
                # Cleanup temporary files
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)
                
        except Exception as e:
            logger.error(f"Channel-based diarization failed: {e}")
            return {"success": False, "reason": str(e)}
    
    def energy_based_diarization(self, audio_path: str) -> Dict[str, Any]:
        """Strategy 2: Energy-based speaker detection with ML transcription"""
        try:
            logger.info("Attempting energy-based diarization...")
            
            # First, get transcription with basic diarization
            result = self.sarvam_client.transcribe_audio(
                audio_path,
                enable_speaker_diarization=True,
                language="unknown"
            )
            
            if not result["success"]:
                return {"success": False, "reason": "Transcription failed"}
            
            segments = result.get("segments", [])
            if not segments:
                return {"success": False, "reason": "No segments found"}
            
            # Apply energy-based correction to segments
            try:
                corrected_segments = analyze_channel_dominance(segments, audio_path)
                
                # Rebuild transcription
                full_transcription = " ".join([seg.get("text", "") for seg in corrected_segments])
                
                return {
                    "success": True,
                    "strategy": "energy_based",
                    "transcription": full_transcription,
                    "segments": corrected_segments,
                    "confidence": 0.7,
                    "original_segments": segments
                }
                
            except Exception as e:
                logger.warning(f"Energy-based correction failed: {e}, using original segments")
                return {
                    "success": True,
                    "strategy": "energy_based_fallback",
                    "transcription": result["transcription"],
                    "segments": segments,
                    "confidence": 0.5
                }
                
        except Exception as e:
            logger.error(f"Energy-based diarization failed: {e}")
            return {"success": False, "reason": str(e)}
    
    def ml_based_diarization(self, audio_path: str, method: str = "sarvam_ai") -> Dict[str, Any]:
        """Strategy 3: Pure ML-based diarization (Sarvam AI or WhisperX)"""
        try:
            logger.info(f"Attempting {method} diarization...")
            
            if method == "sarvam_ai":
                result = self.sarvam_client.transcribe_audio(
                    audio_path,
                    enable_speaker_diarization=True,
                    language="unknown"
                )
                
                if result["success"]:
                    return {
                        "success": True,
                        "strategy": f"ml_{method}",
                        "transcription": result["transcription"],
                        "segments": result.get("segments", []),
                        "confidence": 0.6,
                        "raw_result": result
                    }
                else:
                    return {"success": False, "reason": result.get("error", "Unknown")}
            
            elif method == "whisperx" and self.hf_token:
                # Use WhisperX with diarization
                try:
                    import whisperx
                    
                    # Load models
                    device = "cuda" if os.system("nvidia-smi") == 0 else "cpu"
                    model = whisperx.load_model("large-v3", device, compute_type="float16" if device == "cuda" else "float32")
                    
                    # Transcribe
                    audio = whisperx.load_audio(audio_path)
                    result = model.transcribe(audio, batch_size=16)
                    
                    # Align
                    if result.get("language"):
                        model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
                        result = whisperx.align(result["segments"], model_a, metadata, audio, device)
                        del model_a
                    
                    # Diarize
                    diarize_model = whisperx.diarize.DiarizationPipeline(
                        model_name="pyannote/speaker-diarization-3.1",
                        use_auth_token=self.hf_token,
                        device=device
                    )
                    diarize_segments = diarize_model(audio, min_speakers=2, max_speakers=4)
                    result = whisperx.assign_word_speakers(diarize_segments, result)
                    
                    full_text = " ".join([seg.get("text", "") for seg in result.get("segments", [])])
                    
                    return {
                        "success": True,
                        "strategy": "ml_whisperx",
                        "transcription": full_text,
                        "segments": result.get("segments", []),
                        "confidence": 0.6,
                        "language": result.get("language", "unknown")
                    }
                    
                except Exception as e:
                    logger.error(f"WhisperX diarization failed: {e}")
                    return {"success": False, "reason": str(e)}
            
            else:
                return {"success": False, "reason": f"Method {method} not available"}
                
        except Exception as e:
            logger.error(f"ML-based diarization failed: {e}")
            return {"success": False, "reason": str(e)}
    
    def llm_based_correction(self, segments: List[Dict], full_transcription: str) -> Dict[str, Any]:
        """Strategy 4: LLM-based speaker role correction"""
        try:
            logger.info("Attempting LLM-based speaker correction...")
            
            # Import LLM processor
            from llm import LLMProcessor
            
            # Create mock whisperx data for LLM processing
            mock_data = {
                "call_id": "diarization_correction",
                "segments": segments,
                "ensemble_transcription": full_transcription,
                "language": "hi",
                "language_prob": 0.8
            }
            
            # Initialize LLM processor
            processor = LLMProcessor(
                region="ap-south-1",
                inference_profile_arn=os.environ.get(
                    'BEDROCK_INFERENCE_PROFILE_ARN',
                    'arn:aws:bedrock:ap-south-1:302263040839:inference-profile/apac.anthropic.claude-3-5-sonnet-20240620-v1:0'
                )
            )
            
            # Process with LLM
            analysis = processor.process_transcript(mock_data)
            
            # Extract corrected segments
            corrected_segments = analysis.get("lines", [])
            
            # Convert back to standard format
            final_segments = []
            for line in corrected_segments:
                segment = {
                    "start": line.get("timestamp", [0, 0])[0],
                    "end": line.get("timestamp", [0, 0])[1],
                    "text": line.get("text", ""),
                    "speaker": line.get("role", "Unknown"),  # Use LLM-determined role
                    "confidence": 0.8 if line.get("confidence") == "High" else 0.6,
                    "llm_corrected": True
                }
                final_segments.append(segment)
            
            corrected_transcription = " ".join([seg["text"] for seg in final_segments])
            
            return {
                "success": True,
                "strategy": "llm_corrected",
                "transcription": corrected_transcription,
                "segments": final_segments,
                "confidence": 0.8,
                "analysis": analysis
            }
            
        except Exception as e:
            logger.error(f"LLM-based correction failed: {e}")
            return {"success": False, "reason": str(e)}
    
    def multi_strategy_diarization(self, audio_path: str) -> Dict[str, Any]:
        """
        Main method: Try multiple diarization strategies and select the best one
        """
        logger.info(f"Starting multi-strategy diarization for {audio_path}")
        
        # Step 1: Analyze audio characteristics
        characteristics = self.analyze_audio_characteristics(audio_path)
        recommended_strategies = characteristics.get("recommended_strategies", [])
        
        logger.info(f"Recommended strategies: {recommended_strategies}")
        
        # Step 2: Try strategies in order of recommendation
        results = {}
        best_result = None
        best_confidence = 0.0
        
        # Strategy 1: Channel-based (if stereo)
        if "channel_based" in recommended_strategies:
            channel_result = self.channel_based_diarization(audio_path)
            results["channel_based"] = channel_result
            
            if channel_result.get("success") and channel_result.get("confidence", 0) > best_confidence:
                best_result = channel_result
                best_confidence = channel_result.get("confidence", 0)
                logger.info(f"Channel-based diarization succeeded with confidence {best_confidence}")
        
        # Strategy 2: Energy-based
        if "energy_based" in recommended_strategies and best_confidence < 0.8:
            energy_result = self.energy_based_diarization(audio_path)
            results["energy_based"] = energy_result
            
            if energy_result.get("success") and energy_result.get("confidence", 0) > best_confidence:
                best_result = energy_result
                best_confidence = energy_result.get("confidence", 0)
                logger.info(f"Energy-based diarization succeeded with confidence {best_confidence}")
        
        # Strategy 3: Sarvam AI
        if "sarvam_ai" in recommended_strategies and best_confidence < 0.8:
            sarvam_result = self.ml_based_diarization(audio_path, "sarvam_ai")
            results["sarvam_ai"] = sarvam_result
            
            if sarvam_result.get("success") and sarvam_result.get("confidence", 0) > best_confidence:
                best_result = sarvam_result
                best_confidence = sarvam_result.get("confidence", 0)
                logger.info(f"Sarvam AI diarization succeeded with confidence {best_confidence}")
        
        # Strategy 4: WhisperX (if HF token available)
        if "whisperx" in recommended_strategies and self.hf_token and best_confidence < 0.8:
            whisperx_result = self.ml_based_diarization(audio_path, "whisperx")
            results["whisperx"] = whisperx_result
            
            if whisperx_result.get("success") and whisperx_result.get("confidence", 0) > best_confidence:
                best_result = whisperx_result
                best_confidence = whisperx_result.get("confidence", 0)
                logger.info(f"WhisperX diarization succeeded with confidence {best_confidence}")
        
        # Step 3: Apply LLM correction if confidence is still low
        if best_result and "llm_correction" in recommended_strategies and best_confidence < 0.9:
            logger.info("Applying LLM-based correction to improve accuracy...")
            llm_result = self.llm_based_correction(
                best_result.get("segments", []),
                best_result.get("transcription", "")
            )
            
            if llm_result.get("success"):
                # Combine original result with LLM corrections
                best_result["llm_corrected"] = True
                best_result["segments"] = llm_result.get("segments", best_result.get("segments", []))
                best_result["transcription"] = llm_result.get("transcription", best_result.get("transcription", ""))
                best_result["confidence"] = min(best_result.get("confidence", 0) + 0.2, 1.0)
                best_result["llm_analysis"] = llm_result.get("analysis", {})
                logger.info(f"LLM correction applied, new confidence: {best_result['confidence']}")
        
        # Step 4: Prepare final result
        if not best_result:
            # Fallback: try basic Sarvam AI without diarization
            logger.warning("All diarization strategies failed, using basic transcription")
            fallback_result = self.sarvam_client.transcribe_audio(
                audio_path,
                enable_speaker_diarization=False,
                language="unknown"
            )
            
            if fallback_result["success"]:
                best_result = {
                    "success": True,
                    "strategy": "fallback_no_diarization",
                    "transcription": fallback_result["transcription"],
                    "segments": [{
                        "start": 0,
                        "end": 60,
                        "text": fallback_result["transcription"],
                        "speaker": "Unknown"
                    }],
                    "confidence": 0.3
                }
            else:
                return {
                    "success": False,
                    "reason": "All strategies failed",
                    "attempted_strategies": list(results.keys()),
                    "results": results
                }
        
        # Add metadata
        best_result["audio_characteristics"] = characteristics
        best_result["attempted_strategies"] = list(results.keys())
        best_result["all_results"] = results
        
        logger.info(f"Multi-strategy diarization completed. Best strategy: {best_result.get('strategy')} "
                   f"with confidence {best_result.get('confidence', 0):.2f}")
        
        return best_result

def improve_diarization_accuracy(audio_path: str, hf_token: str = None) -> Dict[str, Any]:
    """
    Main function to improve diarization accuracy using multiple strategies
    
    Args:
        audio_path: Path to audio file
        hf_token: HuggingFace token for WhisperX (optional)
    
    Returns:
        Dict with improved diarization results
    """
    system = ImprovedDiarizationSystem(hf_token=hf_token)
    return system.multi_strategy_diarization(audio_path)

# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python improved_diarization.py <audio_file> [hf_token]")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    hf_token = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    try:
        result = improve_diarization_accuracy(audio_file, hf_token)
        
        if result.get("success"):
            print(f"\n=== IMPROVED DIARIZATION RESULTS ===")
            print(f"Strategy: {result.get('strategy')}")
            print(f"Confidence: {result.get('confidence', 0):.2f}")
            print(f"Transcription: {result.get('transcription', '')[:200]}...")
            print(f"Segments: {len(result.get('segments', []))}")
            
            # Print speaker breakdown
            segments = result.get("segments", [])
            speakers = {}
            for seg in segments:
                speaker = seg.get("speaker", "Unknown")
                speakers[speaker] = speakers.get(speaker, 0) + 1
            
            print(f"Speaker breakdown: {speakers}")
            
        else:
            print(f"Diarization failed: {result.get('reason')}")
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)