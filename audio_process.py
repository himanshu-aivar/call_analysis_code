#!/usr/bin/env python3
"""
Audio Processing Module for Ensemble Whisper with Stereo Channel Support
Improves transcription accuracy through:
- Noise reduction
- Voice Activity Detection (VAD)
- Audio normalization
- Sample rate conversion
- Audio quality validation
- Stereo channel separation for agent/customer distinction
"""

import os
import logging
import numpy as np
import tempfile
from typing import Tuple, Dict, List, Optional

# Import audio processing libraries with fallbacks
try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    logging.warning("librosa not available, some audio processing features will be disabled")

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False
    logging.warning("noisereduce not available, noise reduction will be disabled")

try:
    import webrtcvad
    WEBRTCVAD_AVAILABLE = True
except ImportError:
    WEBRTCVAD_AVAILABLE = False
    logging.warning("webrtcvad not available, Voice Activity Detection will be disabled")

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False
    logging.warning("soundfile not available, some audio I/O features will be disabled")

logger = logging.getLogger(__name__)

# === NEW STEREO CHANNEL FUNCTIONS ===

def load_stereo_audio(file_path: str, sr: int = 16000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load stereo audio file and return separate channels.
    
    Args:
        file_path (str): Path to stereo audio file
        sr (int): Target sample rate
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (left_channel, right_channel) audio data
    """
    if not LIBROSA_AVAILABLE:
        raise ImportError("librosa is required for audio loading but not available")

    try:
        # Load as stereo (mono=False)
        y, _ = librosa.load(file_path, sr=sr, mono=False)
        
        # Handle mono files
        if y.ndim == 1:
            logger.warning(f"Audio file {file_path} is mono, duplicating to both channels")
            return y, y
        
        # Extract channels
        left_channel = y[0] if y.shape[0] >= 1 else np.zeros(y.shape[1])
        right_channel = y[1] if y.shape[0] >= 2 else left_channel.copy()
        
        # Apply gentle normalization
        left_channel = librosa.util.normalize(left_channel, norm=np.inf, axis=0)
        right_channel = librosa.util.normalize(right_channel, norm=np.inf, axis=0)
        
        logger.info(f"Loaded stereo audio: {len(left_channel)} samples at {sr}Hz per channel")
        return left_channel, right_channel
    except Exception as e:
        logger.error(f"Failed to load stereo audio: {e}")
        raise

def separate_channels_by_energy(file_path: str, sr: int = 16000, energy_threshold: float = 1.5) -> Dict[str, np.ndarray]:
    """
    Separate audio channels and assign speaker labels based on energy dominance.
    
    Args:
        file_path (str): Path to stereo audio file
        sr (int): Sample rate
        energy_threshold (float): Ratio threshold for channel dominance
        
    Returns:
        Dict[str, np.ndarray]: Dictionary with 'agent' and 'customer' audio
    """
    left_channel, right_channel = load_stereo_audio(file_path, sr)
    
    # Calculate overall energy per channel
    left_energy = np.mean(left_channel ** 2)
    right_energy = np.mean(right_channel ** 2)
    
    # Assign based on energy (assuming agent is on left channel with higher energy)
    if left_energy > right_energy * energy_threshold:
        logger.info(f"Agent detected on LEFT channel (energy ratio: {left_energy/right_energy:.2f})")
        return {
            'agent': left_channel,
            'customer': right_channel
        }
    elif right_energy > left_energy * energy_threshold:
        logger.info(f"Agent detected on RIGHT channel (energy ratio: {right_energy/left_energy:.2f})")
        return {
            'agent': right_channel,
            'customer': left_channel
        }
    else:
        logger.warning(f"Unclear channel dominance (L/R ratio: {left_energy/right_energy:.2f}), defaulting to left=agent")
        return {
            'agent': left_channel,
            'customer': right_channel
        }

def analyze_channel_dominance(segments: List[Dict], audio_file: str, sr: int = 16000) -> List[Dict]:
    """
    Analyze channel dominance for each segment and assign speaker labels.
    
    Args:
        segments (List[Dict]): List of segments with 'start', 'end', and 'text'
        audio_file (str): Path to stereo audio file
        sr (int): Sample rate
        
    Returns:
        List[Dict]: Segments with corrected speaker labels
    """
    left_channel, right_channel = load_stereo_audio(audio_file, sr)
    
    for segment in segments:
        start_sample = int(segment['start'] * sr)
        end_sample = int(segment['end'] * sr)
        
        # Extract segment from both channels
        left_segment = left_channel[start_sample:end_sample]
        right_segment = right_channel[start_sample:end_sample]
        
        # Calculate energy for this segment
        left_energy = np.mean(left_segment ** 2) if len(left_segment) > 0 else 0
        right_energy = np.mean(right_segment ** 2) if len(right_segment) > 0 else 0
        
        # Assign speaker based on dominant channel
        if left_energy > right_energy * 1.2:  # 20% threshold
            segment['speaker'] = 'Agent'
            segment['channel'] = 'left'
            segment['confidence'] = min(left_energy / (right_energy + 1e-10), 10.0)
        elif right_energy > left_energy * 1.2:
            segment['speaker'] = 'Customer'
            segment['channel'] = 'right'
            segment['confidence'] = min(right_energy / (left_energy + 1e-10), 10.0)
        else:
            # Unclear dominance - use previous speaker or default
            segment['speaker'] = segment.get('speaker', 'Unknown')
            segment['channel'] = 'mixed'
            segment['confidence'] = 1.0
        
        logger.debug(f"Segment {segment['start']:.1f}-{segment['end']:.1f}: {segment['speaker']} "
                    f"(L:{left_energy:.4f}, R:{right_energy:.4f})")
    
    return segments

def preprocess_stereo_channels(input_file: str, output_dir: str, 
                             enable_noise_reduction: bool = True,
                             enable_vad: bool = False,
                             enable_normalization: bool = True) -> Dict[str, str]:
    """
    Preprocess stereo audio by separating and processing each channel.
    
    Args:
        input_file (str): Path to input stereo audio file
        output_dir (str): Directory to save processed channel files
        enable_noise_reduction (bool): Whether to apply noise reduction
        enable_vad (bool): Whether to apply Voice Activity Detection
        enable_normalization (bool): Whether to normalize audio
        
    Returns:
        Dict[str, str]: Paths to processed agent and customer audio files
    """
    logger.info(f"Starting stereo channel preprocessing for {input_file}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Separate channels
    channels = separate_channels_by_energy(input_file)
    
    processed_files = {}
    
    for speaker, audio_data in channels.items():
        # Create output filename
        output_file = os.path.join(output_dir, f"{speaker}_channel.wav")
        
        # Apply processing pipeline to each channel
        processed_audio = audio_data
        
        # Apply noise reduction
        if enable_noise_reduction:
            processed_audio = reduce_noise(processed_audio)
        
        # Apply VAD
        if enable_vad:
            processed_audio = apply_vad(processed_audio, aggressiveness=1)
        
        # Normalize
        if enable_normalization:
            processed_audio = normalize_audio(processed_audio)
        
        # Save processed channel
        save_audio(output_file, processed_audio)
        processed_files[speaker] = output_file
        
        logger.info(f"Processed {speaker} channel saved to {output_file}")
    
    return processed_files

def merge_channel_transcripts(agent_transcript: List[Dict], 
                            customer_transcript: List[Dict]) -> List[Dict]:
    """
    Merge transcripts from separate channels into a single timeline.
    
    Args:
        agent_transcript (List[Dict]): Agent channel transcript segments
        customer_transcript (List[Dict]): Customer channel transcript segments
        
    Returns:
        List[Dict]: Merged transcript sorted by timestamp
    """
    # Add speaker labels
    for segment in agent_transcript:
        segment['speaker'] = 'Agent'
        segment['channel'] = 'left'
    
    for segment in customer_transcript:
        segment['speaker'] = 'Customer'
        segment['channel'] = 'right'
    
    # Merge and sort by start time
    merged = agent_transcript + customer_transcript
    merged.sort(key=lambda x: x.get('start', 0))
    
    logger.info(f"Merged {len(agent_transcript)} agent segments and "
               f"{len(customer_transcript)} customer segments")
    
    return merged

def validate_stereo_audio(file_path: str) -> Dict:
    """
    Validate stereo audio file and analyze channel characteristics.
    
    Args:
        file_path (str): Path to stereo audio file
        
    Returns:
        Dict: Validation results and channel analysis
    """
    if not LIBROSA_AVAILABLE:
        return {"valid": False, "error": "librosa not available"}
    
    try:
        # Load as stereo
        y, sr = librosa.load(file_path, sr=None, mono=False)
        
        # Check if actually stereo
        is_stereo = y.ndim == 2 and y.shape[0] >= 2
        
        if not is_stereo:
            logger.warning(f"Audio file {file_path} is not stereo")
            return {
                "valid": True,
                "is_stereo": False,
                "channels": 1,
                "recommendation": "Convert to stereo or use mono processing"
            }
        
        left_channel = y[0]
        right_channel = y[1]
        
        # Calculate channel statistics
        left_energy = np.mean(left_channel ** 2)
        right_energy = np.mean(right_channel ** 2)
        cross_correlation = np.corrcoef(left_channel, right_channel)[0, 1]
        
        # Check for channel separation
        energy_ratio = max(left_energy, right_energy) / (min(left_energy, right_energy) + 1e-10)
        
        validation_result = {
            "valid": True,
            "is_stereo": True,
            "channels": y.shape[0],
            "duration": len(left_channel) / sr,
            "sample_rate": sr,
            "left_energy": float(left_energy),
            "right_energy": float(right_energy),
            "energy_ratio": float(energy_ratio),
            "cross_correlation": float(cross_correlation),
            "channel_separation": "good" if energy_ratio > 2.0 else "moderate" if energy_ratio > 1.5 else "poor"
        }
        
        # Recommendations
        recommendations = []
        if cross_correlation > 0.9:
            recommendations.append("Channels are highly correlated - may be duplicate mono")
        if energy_ratio < 1.2:
            recommendations.append("Poor channel separation - speakers may be mixed")
        if validation_result["channel_separation"] == "poor":
            recommendations.append("Consider using energy-based post-processing")
        
        validation_result["recommendations"] = recommendations
        
        logger.info(f"Stereo validation - Energy ratio: {energy_ratio:.2f}, "
                   f"Correlation: {cross_correlation:.3f}, "
                   f"Separation: {validation_result['channel_separation']}")
        
        return validation_result
        
    except Exception as e:
        logger.error(f"Stereo audio validation failed: {e}")
        return {"valid": False, "error": str(e)}

# === EXISTING FUNCTIONS (Updated to handle stereo when needed) ===

def validate_audio_quality(audio_path: str) -> dict:
    """
    Validate audio quality for transcription.

    Args:
        audio_path (str): Path to audio file

    Returns:
        dict: Quality metrics and recommendations
    """
    if not LIBROSA_AVAILABLE:
        return {"valid": False, "error": "librosa not available"}

    try:
        y, sr = librosa.load(audio_path, sr=None)

        # Check signal-to-noise ratio
        noise_floor = np.percentile(np.abs(y), 10)
        signal_level = np.percentile(np.abs(y), 90)
        snr = 20 * np.log10(signal_level / noise_floor) if noise_floor > 0 else 0

        # Check for clipping
        clipping_ratio = np.sum(np.abs(y) > 0.95) / len(y)

        # Check audio duration
        duration = len(y) / sr

        # Check for silence at beginning/end
        silence_threshold = 0.01
        start_silence = np.argmax(np.abs(y) > silence_threshold) / sr
        end_silence = duration - (len(y) - np.argmax(np.abs(y[::-1]) > silence_threshold)) / sr

        quality_metrics = {
            "snr_db": snr,
            "clipping_ratio": clipping_ratio,
            "duration_seconds": duration,
            "start_silence": start_silence,
            "end_silence": end_silence,
            "sample_rate": sr,
            "valid": True
        }

        # Quality recommendations
        recommendations = []
        if snr < 10:
            recommendations.append("Low signal-to-noise ratio detected")
        if clipping_ratio > 0.01:
            recommendations.append("Audio clipping detected")
        if duration < 1.0:
            recommendations.append("Audio too short for reliable transcription")
        if start_silence > 2.0 or end_silence > 2.0:
            recommendations.append("Long silence detected at beginning/end")

        quality_metrics["recommendations"] = recommendations
        quality_metrics["needs_preprocessing"] = len(recommendations) > 0

        logger.info(f"Audio quality - SNR: {snr:.1f}dB, Clipping: {clipping_ratio:.1%}, Duration: {duration:.1f}s")

        return quality_metrics

    except Exception as e:
        logger.error(f"Audio quality validation failed: {e}")
        return {"valid": False, "error": str(e)}

def convert_to_wav(input_path, output_path, sample_rate=16000, preserve_stereo=False):
    """
    Convert audio to 16-bit WAV using ffmpeg with improved settings.

    Args:
        input_path (str): Path to input audio file
        output_path (str): Path to output WAV file
        sample_rate (int): Target sample rate (default: 16000)
        preserve_stereo (bool): Whether to preserve stereo channels
    """
    try:
        import subprocess
        
        # Determine channel setting
        channels = "2" if preserve_stereo else "1"
        
        # Improved ffmpeg settings for better audio quality
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-ac", channels, "-ar", str(sample_rate),
            "-acodec", "pcm_s16le",
            "-af", "highpass=f=50,lowpass=f=8000",
            output_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise Exception(f"ffmpeg conversion failed with exit code {result.returncode}: {result.stderr}")
        
        channel_info = "stereo" if preserve_stereo else "mono"
        logger.info(f"Converted {input_path} to {channel_info} WAV format with filtering")
    except Exception as e:
        logger.error(f"Failed to convert audio to WAV: {e}")
        raise

def load_audio(file_path, sr=16000):
    """
    Load audio file using librosa with improved settings.

    Args:
        file_path (str): Path to audio file
        sr (int): Target sample rate

    Returns:
        numpy.ndarray: Audio data
    """
    if not LIBROSA_AVAILABLE:
        raise ImportError("librosa is required for audio loading but not available")

    try:
        # Load with better settings for speech recognition
        y, _ = librosa.load(file_path, sr=sr, mono=True)

        # Apply gentle normalization
        y = librosa.util.normalize(y, norm=np.inf, axis=0)

        logger.info(f"Loaded audio: {len(y)} samples at {sr}Hz")
        return y
    except Exception as e:
        logger.error(f"Failed to load audio: {e}")
        raise

def reduce_noise(audio, sr=16000):
    """
    Reduce noise from audio using noisereduce with improved settings.

    Args:
        audio (numpy.ndarray): Input audio data
        sr (int): Sample rate

    Returns:
        numpy.ndarray: Denoised audio data
    """
    if not NOISEREDUCE_AVAILABLE:
        logger.warning("noisereduce not available, skipping noise reduction")
        return audio

    try:
        logger.info("Applying noise reduction...")

        # Use improved noise reduction settings
        denoised = nr.reduce_noise(
            y=audio,
            sr=sr,
            stationary=False,  # Better for non-stationary noise
            prop_decrease=0.8,  # Less aggressive reduction
            n_fft=2048,
            win_length=2048,
            hop_length=512
        )

        logger.info("Noise reduction completed")
        return denoised
    except Exception as e:
        logger.error(f"Failed to reduce noise: {e}")
        # Return original audio if noise reduction fails
        return audio

def apply_vad(audio, sr=16000, frame_duration_ms=30, aggressiveness=1):
    """
    Apply Voice Activity Detection to keep only speech segments.
    Reduced aggressiveness for better accuracy.

    Args:
        audio (numpy.ndarray): Input audio data
        sr (int): Sample rate
        frame_duration_ms (int): Frame duration in milliseconds
        aggressiveness (int): VAD aggressiveness (0-3, default: 1 for better accuracy)

    Returns:
        numpy.ndarray: Audio with only speech segments
    """
    if not WEBRTCVAD_AVAILABLE:
        logger.warning("webrtcvad not available, skipping Voice Activity Detection")
        return audio

    try:
        logger.info(f"Applying Voice Activity Detection with aggressiveness {aggressiveness}...")
        vad = webrtcvad.Vad(aggressiveness)
        samples_per_frame = int(sr * frame_duration_ms / 1000)

        voiced = []
        total_frames = len(audio) // samples_per_frame
        speech_frames = 0

        # Add padding to handle edge cases
        padded_audio = np.pad(audio, (samples_per_frame, samples_per_frame), mode='edge')

        for i in range(0, len(padded_audio) - samples_per_frame, samples_per_frame):
            frame = padded_audio[i:i + samples_per_frame]
            if len(frame) < samples_per_frame:
                break
            frame_bytes = (frame * 32768).astype(np.int16).tobytes()
            is_voiced = vad.is_speech(frame_bytes, sr)
            if is_voiced:
                voiced.extend(frame)
                speech_frames += 1

        # Remove padding from result
        voiced = voiced[samples_per_frame:-samples_per_frame]

        speech_ratio = speech_frames / total_frames if total_frames > 0 else 0
        logger.info(f"VAD completed: {speech_frames}/{total_frames} frames contain speech ({speech_ratio:.1%})")

        # Ensure we don't return empty audio
        if len(voiced) == 0:
            logger.warning("VAD removed all audio, returning original")
            return audio

        return np.array(voiced)
    except Exception as e:
        logger.error(f"Failed to apply VAD: {e}")
        # Return original audio if VAD fails
        return audio

def normalize_audio(audio):
    """
    Normalize audio to prevent clipping and improve quality.

    Args:
        audio (numpy.ndarray): Input audio data

    Returns:
        numpy.ndarray: Normalized audio data
    """
    try:
        logger.info("Normalizing audio...")

        # Use RMS normalization for better results
        rms = np.sqrt(np.mean(audio**2))
        if rms > 0:
            normalized = audio / rms * 0.1  # Scale to 10% of RMS
        else:
            normalized = audio

        # Ensure no clipping
        max_val = np.max(np.abs(normalized))
        if max_val > 0.95:
            normalized = normalized * 0.95 / max_val

        logger.info("Audio normalization completed")
        return normalized
    except Exception as e:
        logger.error(f"Failed to normalize audio: {e}")
        return audio

def save_audio(output_path, audio, sr=16000):
    """
    Save audio to file using soundfile.

    Args:
        output_path (str): Output file path
        audio (numpy.ndarray): Audio data
        sr (int): Sample rate
    """
    if not SOUNDFILE_AVAILABLE:
        raise ImportError("soundfile is required for audio saving but not available")

    try:
        sf.write(output_path, audio, sr, subtype='PCM_16')
        logger.info(f"Saved processed audio to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save audio: {e}")
        raise

def preprocess_audio(input_file, output_file, enable_noise_reduction=True, enable_vad=False, enable_normalization=True):
    """
    Complete audio preprocessing pipeline with quality validation.

    Args:
        input_file (str): Path to input audio file
        output_file (str): Path to output processed audio file
        enable_noise_reduction (bool): Whether to apply noise reduction
        enable_vad (bool): Whether to apply Voice Activity Detection
        enable_normalization (bool): Whether to normalize audio

    Returns:
        str: Path to processed audio file
    """
    try:
        logger.info(f"Starting audio preprocessing for {input_file}")

        # Step 0: Validate audio quality
        quality_metrics = validate_audio_quality(input_file)
        if not quality_metrics.get("valid", False):
            logger.warning(f"Audio quality issues detected: {quality_metrics.get('error', 'Unknown')}")

        # Create temporary file for WAV conversion
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_wav:
            temp_wav_path = temp_wav.name

        try:
            # Step 1: Convert to WAV format with filtering
            logger.info("Step 1: Converting to WAV format...")
            convert_to_wav(input_file, temp_wav_path)

            # Step 2: Load audio
            logger.info("Step 2: Loading audio...")
            audio = load_audio(temp_wav_path)

            # Step 3: Apply noise reduction (optional)
            if enable_noise_reduction and quality_metrics.get("snr_db", 100) < 15:
                audio = reduce_noise(audio)

            # Step 4: Apply Voice Activity Detection (optional)
            if enable_vad:
                audio = apply_vad(audio, aggressiveness=1)  # Use least aggressive setting to prevent cutting speech

            # Step 5: Normalize audio (optional)
            if enable_normalization:
                audio = normalize_audio(audio)

            # Step 6: Save processed audio
            logger.info("Step 6: Saving processed audio...")
            save_audio(output_file, audio)

            logger.info(f"Audio preprocessing completed successfully")
            return output_file

        finally:
            # Clean up temporary file
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)

    except Exception as e:
        logger.error(f"Audio preprocessing failed: {e}")
        raise

def get_audio_duration(file_path):
    """
    Get the duration of an audio file.

    Args:
        file_path (str): Path to audio file

    Returns:
        float: Duration in seconds
    """
    if not LIBROSA_AVAILABLE:
        logger.error("librosa is required for getting audio duration but not available")
        return 0.0

    try:
        y, sr = librosa.load(file_path, sr=None)
        duration = len(y) / sr
        return duration
    except Exception as e:
        logger.error(f"Failed to get audio duration: {e}")
        return 0.0

def validate_audio_file(file_path):
    """
    Validate that an audio file can be processed.

    Args:
        file_path (str): Path to audio file

    Returns:
        bool: True if file is valid, False otherwise
    """
    if not LIBROSA_AVAILABLE:
        logger.error("librosa is required for audio validation but not available")
        return False

    try:
        if not os.path.exists(file_path):
            logger.error(f"Audio file does not exist: {file_path}")
            return False

        # Try to load the audio
        y, sr = librosa.load(file_path, sr=None)
        duration = len(y) / sr

        if duration <= 0:
            logger.error(f"Audio file has zero or negative duration: {duration}")
            return False

        if duration > 3600:  # 1 hour limit
            logger.warning(f"Audio file is very long: {duration:.1f} seconds")

        # Check for valid audio content
        if np.max(np.abs(y)) < 0.001:
            logger.error("Audio file appears to be silent or corrupted")
            return False

        logger.info(f"Audio file validation passed: {duration:.1f} seconds, {sr}Hz")
        return True

    except Exception as e:
        logger.error(f"Audio file validation failed: {e}")
        return False

# === EXAMPLE USAGE FOR STEREO PROCESSING ===

def process_call_recording(input_file: str, output_dir: str) -> Dict:
    """
    Complete pipeline for processing call recordings with agent/customer separation.
    
    Args:
        input_file (str): Path to stereo call recording
        output_dir (str): Directory for output files
        
    Returns:
        Dict: Processing results and file paths
    """
    logger.info(f"Processing call recording: {input_file}")
    
    # Step 1: Validate stereo audio
    validation = validate_stereo_audio(input_file)
    if not validation.get("valid", False):
        raise ValueError(f"Invalid audio file: {validation.get('error', 'Unknown')}")
    
    # Step 2: Process stereo channels
    processed_files = preprocess_stereo_channels(
        input_file, 
        output_dir,
        enable_noise_reduction=True,
        enable_vad=False,  # Disable VAD for call recordings to avoid cutting speech
        enable_normalization=True
    )
    
    result = {
        "validation": validation,
        "processed_files": processed_files,
        "agent_file": processed_files.get("agent"),
        "customer_file": processed_files.get("customer"),
        "ready_for_transcription": True
    }
    
    logger.info("Call recording processing completed successfully")
    return result

# Example usage
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage:")
        print("  Mono processing: python audio_process.py <input_file> <output_file>")
        print("  Stereo processing: python audio_process.py <input_file> <output_dir> --stereo")
        sys.exit(1)

    input_file = sys.argv[1]
    output_path = sys.argv[2]
    is_stereo = "--stereo" in sys.argv

    # Configure logging
    logging.basicConfig(level=logging.INFO)

    try:
        if is_stereo:
            # Process as stereo call recording
            result = process_call_recording(input_file, output_path)
            print("Stereo call processing completed successfully!")
            print(f"Agent audio: {result['agent_file']}")
            print(f"Customer audio: {result['customer_file']}")
        else:
            # Process as mono audio
            preprocess_audio(input_file, output_path)
            print("Audio preprocessing completed successfully!")
    except Exception as e:
        print(f"Audio processing failed: {e}")
        sys.exit(1)

