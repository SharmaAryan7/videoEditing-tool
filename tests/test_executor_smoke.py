"""
test_executor_smoke.py

PURPOSE:
A self-contained correctness check for executor.py that doesn't depend on
real footage (which is gitignored and never in the repo). It generates its
own synthetic 8-second source video — four 2-second solid-color chunks, plus
a continuous audio tone — builds a hand-crafted timeline_spec.json that
exercises every supported effect at once (fade_in, zoom_in, speed_up,
fade_out, add_audio), renders it, and asserts:

  1. The render doesn't crash.
  2. The final duration matches what the speed_up-adjusted math predicts.
  3. Sampled frames at known timestamps show the color we'd expect if
     segment removal, remapping, and effect windows all landed correctly
     (not just "a video came out the other end").

This is a regression test: if a future change to executor.py breaks the
segment-slicing or timestamp math, this test will catch a visibly wrong
frame color, not just a missing exception.

Run with: python tests/test_executor_smoke.py
Cleans up all generated files (source video, spec, output, audio asset)
when it finishes, whether it passes or fails.
"""

import os
import sys
import json
import shutil
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from moviepy import ColorClip, concatenate_videoclips
from moviepy.audio.AudioClip import AudioClip
import numpy as np

from executor.executor import build_video

# Chunk colors, 2 seconds each, 8s total: red, green, blue, yellow
CHUNKS = [
    ((200, 50, 50), 2),
    ((50, 200, 50), 2),
    ((50, 50, 200), 2),
    ((200, 200, 50), 2),
]


def make_synthetic_source(path):
    clips = [ColorClip(size=(320, 240), color=c, duration=d) for c, d in CHUNKS]
    video = concatenate_videoclips(clips)
    audio = AudioClip(lambda t: 0.1 * np.sin(2 * np.pi * 440 * t), duration=video.duration, fps=44100)
    video = video.with_audio(audio)
    video.write_videofile(path, fps=24, codec="libx264", audio_codec="aac", logger=None)
    video.close()


def make_synthetic_audio_asset(path):
    beep = AudioClip(lambda t: 0.3 * np.sin(2 * np.pi * 880 * t), duration=0.5, fps=44100)
    beep.write_audiofile(path, logger=None)
    beep.close()


def build_test_spec(source_path):
    """
    Segments kept: [0,3) and [4,8) -> removes [3,4) (a 1s gap).
    Effects deliberately hit: fade_in at seg0 start, zoom_in mid-seg0,
    speed_up + fade_out both in seg1 (non-overlapping local windows),
    add_audio as an independent overlay.
    """
    return {
        "source_video": source_path,
        "original_duration_seconds": 8.0,
        "final_duration_seconds": 7.0,  # before accounting for speed_up drift
        "target_duration_seconds": None,
        "segments_to_keep": [
            {"start": 0.0, "end": 3.0},
            {"start": 4.0, "end": 8.0},
        ],
        "effects": [
            {"action": "fade_in", "original_timestamp": 0.0, "new_timestamp": 0.0,
             "parameters": {"duration_seconds": 0.5}, "timestamp_was_clamped": False},
            {"action": "zoom_in", "original_timestamp": 1.0, "new_timestamp": 1.0,
             "parameters": {"duration_seconds": 1.0}, "timestamp_was_clamped": False},
            {"action": "add_audio", "original_timestamp": 6.0, "new_timestamp": 5.0,
             "parameters": {"audio_file": "beep.mp3"}, "timestamp_was_clamped": False},
            {"action": "speed_up", "original_timestamp": 4.5, "new_timestamp": 3.5,
             "parameters": {"duration_seconds": 1.0, "factor": 2.0}, "timestamp_was_clamped": False},
            {"action": "fade_out", "original_timestamp": 7.5, "new_timestamp": 6.5,
             "parameters": {"duration_seconds": 0.5}, "timestamp_was_clamped": False},
        ],
        "editorial_cut_points": [],
        "general_instructions": "Synthetic smoke test spec.",
        "unmapped_instructions": [],
    }


def get_frame_color(video_path, t, sample_point=(160, 120)):
    from moviepy import VideoFileClip
    clip = VideoFileClip(video_path)
    frame = clip.get_frame(min(t, clip.duration - 0.001))
    clip.close()
    x, y = sample_point
    return tuple(int(v) for v in frame[y, x])


def color_close(actual, expected, tolerance=40):
    return all(abs(a - e) <= tolerance for a, e in zip(actual, expected))


def run():
    tmpdir = tempfile.mkdtemp(prefix="executor_smoke_")
    source_path = os.path.join(tmpdir, "source.mp4")
    spec_path = os.path.join(tmpdir, "timeline_spec.json")
    audio_asset_dir = os.path.join(tmpdir, "assets", "audio")
    output_path = os.path.join(tmpdir, "output.mp4")

    failures = []
    try:
        os.makedirs(audio_asset_dir, exist_ok=True)
        print("Generating synthetic source video...")
        make_synthetic_source(source_path)
        make_synthetic_audio_asset(os.path.join(audio_asset_dir, "beep.mp3"))

        spec = build_test_spec(source_path)
        with open(spec_path, "w") as f:
            json.dump(spec, f)

        # Point the executor's audio-asset lookup at our temp dir for this run
        import executor.executor as executor_module
        original_audio_dir = executor_module.AUDIO_ASSETS_DIR
        executor_module.AUDIO_ASSETS_DIR = audio_asset_dir

        print("Running build_video()...")
        build_video(spec_path, output_path=output_path)

        executor_module.AUDIO_ASSETS_DIR = original_audio_dir

        # ---- Assertions ----
        from moviepy import VideoFileClip
        rendered = VideoFileClip(output_path)
        actual_duration = round(rendered.duration, 2)
        rendered.close()

        expected_duration = 6.5  # 7.0 - 0.5s saved by the 2x speed_up on a 1.0s window
        if abs(actual_duration - expected_duration) > 0.15:
            failures.append(f"Duration mismatch: got {actual_duration}s, expected ~{expected_duration}s")
        else:
            print(f"  ✅ Duration correct: {actual_duration}s")

        checks = [
            (2.9, (50, 200, 50), "end of segment 0 (green, just before the removed gap)"),
            (3.1, (50, 50, 200), "start of segment 1 (blue, right after the removed gap)"),
            (4.5, (200, 200, 50), "post speed-up window (yellow, arrives early due to 2x speed)"),
        ]
        for t, expected_color, label in checks:
            actual_color = get_frame_color(output_path, t)
            if color_close(actual_color, expected_color):
                print(f"  ✅ t={t}s ({label}): {actual_color} ≈ expected {expected_color}")
            else:
                failures.append(f"t={t}s ({label}): got {actual_color}, expected ≈{expected_color}")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if failures:
        print("\n❌ SMOKE TEST FAILED:")
        for f in failures:
            print(f"   - {f}")
        sys.exit(1)
    else:
        print("\n✅ All smoke test checks passed.")


if __name__ == "__main__":
    run()