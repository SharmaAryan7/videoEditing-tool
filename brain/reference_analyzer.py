"""
reference_analyzer.py

PURPOSE:
The first real piece of "Mode B" — analyzes a REFERENCE video's editing
rhythm so later stages can learn from real numbers instead of guessing
"how fast should this be cut."

SCOPE FOR V1 (deliberately narrow, flagged honestly):
This version extracts PACING metrics only — shot/cut frequency and shot
length distribution, using real shot-boundary detection (via PySceneDetect),
plus the reference's own silence/speech density (reusing the same real
audio-volume approach already proven in footage_analyzer.py).

NOT YET BUILT (real gaps, deliberately deferred, not silently skipped):
    - Zoom/camera-movement detection — needs real computer vision (optical
      flow or feature tracking), genuinely complex, higher risk of being
      wrong if rushed. Deferred to a later pass once pacing analysis proves
      useful on its own.
    - Caption style/frequency detection — would need OCR (e.g. pytesseract
      + a separate Tesseract system install, similar setup friction to
      FFmpeg). Deferred.
    - Hook/ending STRUCTURAL analysis (what makes the first 3 seconds a
      "hook") — this is a semantic/creative judgment call, not something
      quantitative pacing metrics alone can answer. Deferred to whenever
      we build the actual creative-decision layer on top of this data.

Expected input:
    A reference video file path

Expected output:
    A JSON file in data/reference_analysis/, containing:
        - total_duration_seconds
        - num_shots
        - avg_shot_length_seconds
        - shortest_shot_seconds / longest_shot_seconds
        - cuts_per_minute
        - shot_lengths (full list, in order — the actual "rhythm pattern")
        - silence_ratio (fraction of the video that's silence, reusing
          the same real audio-volume detection as footage_analyzer.py)

REQUIREMENTS:
    pip install scenedetect[opencv]
    (FFmpeg already required elsewhere in this project)
"""

import os
import json
from moviepy import VideoFileClip
from pydub import AudioSegment
from pydub.silence import detect_silence

REFERENCE_ANALYSIS_DIR = os.path.join("data", "reference_analysis")
TEMP_AUDIO_DIR = os.path.join("data", "reference_analysis", "_temp_audio")

SILENCE_THRESH_DB = -40
MIN_SILENCE_LEN_MS = 600


def detect_shots(video_path):
    """
    Uses PySceneDetect to find real shot/cut boundaries in the reference
    video. Returns a list of shot lengths in seconds, in order.
    """
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector

    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector())
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()

    shot_lengths = []
    for start, end in scene_list:
        length = end.seconds - start.seconds
        shot_lengths.append(round(length, 2))

    return shot_lengths


def analyze_reference_audio_silence(video_path):
    """
    Reuses the same real audio-volume silence detection approach as
    footage_analyzer.py, to compute what fraction of the reference video
    is silence vs speech/sound.
    """
    clip = VideoFileClip(video_path)
    duration = clip.duration

    if clip.audio is None:
        clip.close()
        return 0.0, duration

    os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
    temp_wav_path = os.path.join(TEMP_AUDIO_DIR, "ref_temp.wav")
    clip.audio.write_audiofile(temp_wav_path, logger=None)
    clip.close()

    audio = AudioSegment.from_wav(temp_wav_path)
    silence_ranges_ms = detect_silence(
        audio, min_silence_len=MIN_SILENCE_LEN_MS, silence_thresh=SILENCE_THRESH_DB
    )
    os.remove(temp_wav_path)

    total_silence_ms = sum(end - start for start, end in silence_ranges_ms)
    silence_ratio = round((total_silence_ms / 1000) / duration, 3) if duration > 0 else 0.0

    return silence_ratio, duration


def analyze_reference_video(video_path):
    """
    Main entry point. Analyzes a reference video's cut rhythm and silence
    ratio, saving the result as a JSON style profile.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Reference video not found: {video_path}")

    print(f"Detecting shots/cuts in {video_path}...")
    shot_lengths = detect_shots(video_path)

    print("Analyzing audio silence ratio...")
    silence_ratio, duration = analyze_reference_audio_silence(video_path)

    num_shots = len(shot_lengths)
    if num_shots == 0:
        print("⚠️  No shot boundaries detected — treating whole video as one shot.")
        shot_lengths = [round(duration, 2)]
        num_shots = 1

    avg_shot_length = round(sum(shot_lengths) / num_shots, 2)
    cuts_per_minute = round((num_shots / duration) * 60, 2) if duration > 0 else 0.0

    profile = {
        "source_video": video_path,
        "total_duration_seconds": round(duration, 2),
        "num_shots": num_shots,
        "avg_shot_length_seconds": avg_shot_length,
        "shortest_shot_seconds": min(shot_lengths),
        "longest_shot_seconds": max(shot_lengths),
        "cuts_per_minute": cuts_per_minute,
        "shot_lengths": shot_lengths,
        "silence_ratio": silence_ratio,
    }

    os.makedirs(REFERENCE_ANALYSIS_DIR, exist_ok=True)
    clip_name = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(REFERENCE_ANALYSIS_DIR, f"{clip_name}_reference_profile.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    print(f"\n✅ Reference style profile saved to {output_path}")
    print(f"   {num_shots} shots detected, avg {avg_shot_length}s/shot, {cuts_per_minute} cuts/min")
    print(f"   Silence ratio: {silence_ratio * 100:.1f}%")

    return profile


if __name__ == "__main__":
    import sys
    test_video = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "raw", "clip3.mp4")
    analyze_reference_video(test_video)