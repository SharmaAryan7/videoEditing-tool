"""
clip_sequencer.py

PURPOSE:
Enables multi-clip support WITHOUT touching any of the already-working,
already-tested pipeline stages (footage_analyzer, prompt_enhancer,
creative_planner, timeline_spec_builder, executor). Instead of making every
stage "clip-aware," this stage joins multiple source clips into ONE combined
video first — the rest of the pipeline then runs exactly as it always has,
on what looks like a single source clip.

ORDERING:
Clips are joined in the exact order given (list order = final sequence
order). There is no automatic reordering, no scene-matching, no smart
sequencing — this is purely mechanical concatenation. If you want a
different order, pass the paths in that order.

KNOWN COST (flagged, not hidden):
This adds an extra full encode/decode pass. The combined video gets
re-encoded here, and then the FINAL output gets re-encoded again later by
executor.py — meaning the footage is encoded twice total instead of once.
For short-form clips this is a minor, acceptable quality/time cost, but
it's a real one, not free.

AUDIO AT BOUNDARIES:
Cuts between clips are hard cuts (no crossfade). This matches how a real
editor's rough assembly cut usually looks before polish — acceptable for
an ~80%-done draft, not a final polish decision.

Expected input:
    An ordered list of video file paths (e.g. from data/raw/)

Expected output:
    data/sequenced/<job>_combined.mp4      (the joined video)
    data/sequenced/<job>_boundaries.json    (metadata: which original clip
        occupies which time range in the combined video — kept for
        reference/debugging, not required by anything downstream yet)
"""

import os
import json
from moviepy import VideoFileClip, concatenate_videoclips

SEQUENCED_DIR = os.path.join("data", "sequenced")


def sequence_clips(video_paths, job_name="combined"):
    """
    Joins the given video files, in the given order, into one combined
    video. Returns (combined_video_path, boundaries_list).

    boundaries_list is a list of dicts:
        {"source_file": path, "start": seconds, "end": seconds}
    describing which original clip occupies which range of the COMBINED
    video's timeline.
    """
    if not video_paths:
        raise ValueError("sequence_clips() was given an empty list of video paths.")

    if len(video_paths) == 1:
        raise ValueError(
            "Only one clip was given — clip_sequencer is for MULTIPLE clips. "
            "For a single clip, skip this step and use the video path directly."
        )

    for path in video_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Clip not found: {path}")

    os.makedirs(SEQUENCED_DIR, exist_ok=True)

    print(f"Loading {len(video_paths)} clips in order...")
    clips = [VideoFileClip(p) for p in video_paths]

    boundaries = []
    cursor = 0.0
    for path, clip in zip(video_paths, clips):
        duration = round(clip.duration, 2)
        boundaries.append({
            "source_file": path,
            "start": round(cursor, 2),
            "end": round(cursor + duration, 2),
        })
        cursor += duration

    print("Concatenating clips...")
    combined_clip = concatenate_videoclips(clips)

    combined_video_path = os.path.join(SEQUENCED_DIR, f"{job_name}_combined.mp4")
    print(f"Exporting combined video to {combined_video_path} ...")
    combined_clip.write_videofile(combined_video_path, codec="libx264", audio_codec="aac")

    for clip in clips:
        clip.close()
    combined_clip.close()

    boundaries_path = os.path.join(SEQUENCED_DIR, f"{job_name}_boundaries.json")
    with open(boundaries_path, "w", encoding="utf-8") as f:
        json.dump(boundaries, f, indent=2)

    print(f"\n✅ Combined video saved to {combined_video_path}")
    print(f"   Boundaries saved to {boundaries_path}")
    print(f"   Total combined duration: {round(cursor, 2)}s across {len(video_paths)} clip(s)")

    return combined_video_path, boundaries


if __name__ == "__main__":
    # Standalone test — adjust these paths to point at real clips you have
    test_clips = [
        os.path.join("data", "raw", "clip1.mp4"),
        os.path.join("data", "raw", "clip3.mp4"),
    ]
    combined_path, boundaries = sequence_clips(test_clips, job_name="test")
    print(json.dumps(boundaries, indent=2))