import os
import json
import logging
import torch
import torchaudio
from pathlib import Path
from pydub import AudioSegment
from silero_vad import get_speech_timestamps, read_audio
from sarvam_integration import SarvamAIClient

# === CONFIGURATION ===
INPUT_DIR = "data_1"
OUTPUT_DIR = "output_results"
API_KEY = "sk_51hm9r2n_yu6MhskUDrVC294VZrpzyjhE"
MODEL_ID = "saarika:v2.5"
VAD_THRESHOLD = 0.3  # Higher = less sensitive
MIN_SEGMENT_DURATION = 0.1  # seconds

# === SETUP ===
os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, "batch_run.log")),
        logging.StreamHandler()
    ]
)

# === PRELOAD VAD MODEL ===
device = torch.device("cpu")
vad_model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad', force_reload=False, onnx=False)
get_speech_timestamps, _, _ = utils[:3]

# === FUNCTIONS ===

def split_audio_with_vad(wav_path: str, output_dir: str, prefix: str) -> list:
    """Apply VAD and return list of segment paths with timing info"""
    logging.info(f"Running VAD on {prefix} channel...")

    # Load audio with torchaudio
    wav, sr = torchaudio.load(wav_path)

    # Convert to mono if necessary
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0)  # 1-D mono tensor
    else:
        wav = wav.squeeze()  # ensure 1-D

    # Resample to 16kHz if needed
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
        wav = resampler(wav)
        sr = 16000

    # Check length
    if wav.numel() == 0:
        logging.error(f"Audio {wav_path} is empty after processing.")
        return []

    # Run Silero VAD
    speech_timestamps = get_speech_timestamps(
        wav,
        vad_model,
        threshold=VAD_THRESHOLD,
        sampling_rate=sr
    )

    segments_info = []
    for i, ts in enumerate(speech_timestamps):
        start_ms = ts['start'] / sr * 1000
        end_ms = ts['end'] / sr * 1000
        duration_sec = (end_ms - start_ms) / 1000

        if duration_sec < MIN_SEGMENT_DURATION:
            continue

        audio_segment = AudioSegment.from_file(wav_path)
        segment_audio = audio_segment[start_ms:end_ms]

        seg_path = os.path.join(output_dir, f"{prefix}_seg_{i:03d}.wav")
        segment_audio.export(seg_path, format="wav")

        segments_info.append({
            'path': seg_path,
            'start': start_ms / 1000.0,
            'end': end_ms / 1000.0
        })

    logging.info(f"VAD produced {len(segments_info)} segments for {prefix}")
    return segments_info


def transcribe_segments(segments_info: list, client, model_id: str) -> list:
    """Transcribe each segment and attach timing"""
    results = []
    for seg in segments_info:
        try:
            res = client.transcribe_audio(
                audio_file_path=seg['path'],
                model_id=model_id,
                language="unknown",
                enable_speaker_diarization=False,
                use_enhanced_processing=True
            )
            if res.get("success") and res.get("transcription", "").strip():
                results.append({
                    'start': seg['start'],
                    'end': seg['end'],
                    'text': res["transcription"].strip(),
                    'speaker': 'SPEAKER_UNKNOWN'
                })
        except Exception as e:
            logging.warning(f"Failed to transcribe {seg['path']}: {e}")
    return results

def process_stereo_file(file_path: str, client):
    base_name = Path(file_path).stem
    temp_dir = os.path.join(OUTPUT_DIR, f"{base_name}_temp")
    os.makedirs(temp_dir, exist_ok=True)

    # 1. Split stereo channels
    audio = AudioSegment.from_file(file_path)
    if audio.channels != 2:
        logging.warning(f"{base_name} is not stereo. Skipping.")
        return

    left, right = audio.split_to_mono()
    left_path = os.path.join(temp_dir, "left.wav")
    right_path = os.path.join(temp_dir, "right.wav")
    left.export(left_path, format="wav")
    right.export(right_path, format="wav")

    # 2. VAD on each channel
    left_segments = split_audio_with_vad(left_path, temp_dir, "left")
    right_segments = split_audio_with_vad(right_path, temp_dir, "right")

    # 3. Transcribe each segment
    left_results = transcribe_segments(left_segments, client, MODEL_ID)
    right_results = transcribe_segments(right_segments, client, MODEL_ID)

    # 4. Assign speakers
    for r in left_results:
        r['speaker'] = "SPEAKER_00"
    for r in right_results:
        r['speaker'] = "SPEAKER_01"

    # 5. Merge and sort by start time
    all_segments = sorted(left_results + right_results, key=lambda x: x['start'])

    # 6. Save final JSON
    full_text = " ".join(seg['text'] for seg in all_segments)
    final_result = {
        "transcription": full_text,
        "segments": all_segments,
        "processing_method": "channel_split_vad",
        "left_segments_count": len(left_results),
        "right_segments_count": len(right_results)
    }

    output_path = os.path.join(OUTPUT_DIR, f"{base_name}.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)

    logging.info(f"✅ Saved final result: {output_path}")
    logging.info(f"   Left segments: {len(left_results)}, Right: {len(right_results)}")

def main():
    if not API_KEY:
        raise RuntimeError("API key is missing")

    client = SarvamAIClient(api_key=API_KEY)
    audio_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(".wav")]

    if not audio_files:
        logging.warning("No .wav files found.")
        return

    for filename in audio_files:
        logging.info(f"▶️ Processing: {filename}")
        full_path = os.path.join(INPUT_DIR, filename)
        try:
            process_stereo_file(full_path, client)
        except Exception as e:
            logging.error(f"Failed to process {filename}: {e}")

    logging.info("\n=== DONE ===")

if __name__ == "__main__":
    main()
