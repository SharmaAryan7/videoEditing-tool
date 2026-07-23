"""
footage_analyzer.py

PURPOSE:
Analyzes a raw video file and detects silence gaps (pauses / dead air) directly
from the actual audio waveform — no transcription, no captions, no Whisper.

Captions are provided separately by the user, so this file's only job now is:
  1. Basic clip metadata (duration, resolution, fps)
  2. Silence gaps, detected from real audio volume

This JSON becomes real data the Creative Planner will reason over later,
to decide what dead air to cut.

REQUIREMENTS:
- pydub must be installed (pip install pydub)
- FFmpeg must be installed as a real system program on PATH
  (pydub uses it internally for audio extraction/conversion)

Expected input:
    A video file path (e.g. data/raw/clip1.mp4)

Expected output:
    A JSON file in data/analysis/, named after the input file
    (e.g. clip1_analysis.json)
"""

import os
import json
from moviepy import VideoFileClip
from pydub import AudioSegment
from pydub.silence import detect_silence

ANALYSIS_DIR = os.path.join("data", "analysis")
TEMP_AUDIO_DIR = os.path.join("data", "analysis", "_temp_audio")

# Silence detection tuning:
# - SILENCE_THRESH_DB: audio quieter than this (in dBFS) counts as "silence"
#   -40 dBFS is a reasonable starting point for typical talking-head footage.
#   Lower (more negative) = stricter/quieter required to count as silence.
# - MIN_SILENCE_LEN_MS: minimum length of a quiet stretch (in milliseconds)
#   to count as a real silence gap, not just a natural pause between words.
SILENCE_THRESH_DB = -40
MIN_SILENCE_LEN_MS = 600  # 0.6 seconds, matches our earlier gap threshold


def get_video_metadata(video_path):
    """Pulls basic technical facts about the clip using MoviePy."""
    clip = VideoFileClip(video_path)
    metadata = {
        "duration_seconds": round(clip.duration, 2),
        "resolution": list(clip.size),  # [width, height]
        "fps": clip.fps,
        "has_audio": clip.audio is not None,
    }
    clip.close()
    return metadata


def extract_audio_to_wav(video_path, temp_path):
    """Extracts the audio track from the video and saves it as a temporary WAV file."""
    clip = VideoFileClip(video_path)
    if clip.audio is None:
        clip.close()
        return False
    clip.audio.write_audiofile(temp_path, logger=None)
    clip.close()
    return True


def detect_silence_gaps(wav_path, video_duration):
    """
    Runs pydub's silence detection on the extracted audio and returns a list
    of silence gaps as {start, end, duration} in seconds.
    """
    audio = AudioSegment.from_wav(wav_path)

    silence_ranges_ms = detect_silence(
        audio,
        min_silence_len=MIN_SILENCE_LEN_MS,
        silence_thresh=SILENCE_THRESH_DB,
    )

    gaps = []
    for start_ms, end_ms in silence_ranges_ms:
        start_sec = round(start_ms / 1000, 2)
        end_sec = round(end_ms / 1000, 2)
        gaps.append({
            "start": start_sec,
            "end": end_sec,
            "duration": round(end_sec - start_sec, 2),
        })

    return gaps


def analyze_footage(video_path):
    """
    Main entry point. Analyzes a single video file's metadata and silence gaps,
    and saves the result as a JSON file in data/analysis/.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

    print(f"Reading metadata for {video_path}...")
    metadata = get_video_metadata(video_path)

    silence_gaps = []
    if metadata["has_audio"]:
        filename = os.path.splitext(os.path.basename(video_path))[0]
        temp_wav_path = os.path.join(TEMP_AUDIO_DIR, f"{filename}_temp.wav")

        print("Extracting audio for silence analysis...")
        extract_audio_to_wav(video_path, temp_wav_path)

        print("Detecting silence gaps from audio...")
        silence_gaps = detect_silence_gaps(temp_wav_path, metadata["duration_seconds"])

        # Clean up temp audio file
        os.remove(temp_wav_path)
    else:
        print("No audio track found in this clip — skipping silence detection.")

    analysis_result = {
        "video_path": video_path,
        "duration_seconds": metadata["duration_seconds"],
        "resolution": metadata["resolution"],
        "fps": metadata["fps"],
        "has_audio": metadata["has_audio"],
        "silence_gaps": silence_gaps,
    }

    filename = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(ANALYSIS_DIR, f"{filename}_analysis.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(analysis_result, f, indent=2)

    print(f"\n✅ Analysis saved to {output_path}")
    return analysis_result


if __name__ == "__main__":
    # Test run on clip1.mp4 — change this path to test other files
    test_video = os.path.join("data", "raw", "clip3.mp4")
    analyze_footage(test_video)