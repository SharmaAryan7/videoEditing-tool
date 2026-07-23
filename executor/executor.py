"""
moviepy_executor.py

PURPOSE (today's test only):
This is NOT the real executor yet. This is a bare-bones sanity check to prove
MoviePy can load, trim, join, and export video files on this machine.

No AI, no timeline spec, no decision-making happens here. All values below
(trim length, clip order) are hardcoded on purpose, just to prove the "hands"
of the system work before we build the "brain" on top of it.

Expected input:
    data/raw/clip1.mp4
    data/raw/clip2.mp4

Expected output:
    data/output/test_output.mp4
"""

import os
from moviepy import VideoFileClip, concatenate_videoclips

# ---- Paths ----
RAW_DIR = os.path.join("data", "raw")
OUTPUT_DIR = os.path.join("data", "output")

CLIP1_PATH = os.path.join(RAW_DIR, "clip1.mp4")
CLIP2_PATH = os.path.join(RAW_DIR, "clip2.mp4")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "test_output.mp4")

# How many seconds to keep from the start of each clip (hardcoded for this test)
TRIM_SECONDS = 3


def run_test():
    # Make sure the output folder exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Check input files actually exist before trying anything
    for path in [CLIP1_PATH, CLIP2_PATH]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Expected input file not found: {path}\n"
                f"Make sure your clips are placed in the 'data/raw/' folder "
                f"with the exact filenames clip1.mp4 and clip2.mp4."
            )

    print("Loading clip1...")
    clip1 = VideoFileClip(CLIP1_PATH)

    print("Loading clip2...")
    clip2 = VideoFileClip(CLIP2_PATH)

    # Trim each clip to the first TRIM_SECONDS seconds
    # (guard against a clip being shorter than TRIM_SECONDS)
    trim1 = min(TRIM_SECONDS, clip1.duration)
    trim2 = min(TRIM_SECONDS, clip2.duration)

    print(f"Trimming clip1 to first {trim1} seconds...")
    clip1_trimmed = clip1.subclipped(0, trim1)

    print(f"Trimming clip2 to first {trim2} seconds...")
    clip2_trimmed = clip2.subclipped(0, trim2)

    print("Joining clips...")
    final_clip = concatenate_videoclips([clip1_trimmed, clip2_trimmed])

    print(f"Exporting to {OUTPUT_PATH} ...")
    final_clip.write_videofile(OUTPUT_PATH, codec="libx264", audio_codec="aac")

    # Clean up (releases file handles properly)
    clip1.close()
    clip2.close()
    final_clip.close()

    print("\n✅ Done. Check data/output/test_output.mp4")


if __name__ == "__main__":
    run_test()