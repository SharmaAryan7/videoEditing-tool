"""
filler_word_remover.py

PURPOSE:
Detects common filler words ("um", "uh", etc.) from the raw footage's word-
level transcript, and generates delete_segment commands to cut them out.
Reuses TWO already-proven pieces of infrastructure — Whisper word-level
transcription (caption_generator.py) and mid-video segment removal
(delete_segment, already supported end-to-end) — glued together, not new
unverified code.

WORD LIST (deliberately conservative):
Only genuinely non-lexical filler sounds are removed automatically — "um",
"uh", "erm", "hmm", etc. Words like "like", "so", "actually" are NOT
included, since they're often meaningful parts of a sentence, not fillers —
removing them automatically would risk mangling real speech.

OUTPUT FORMAT MATCHES prompt_enhancer.py'S COMMANDS EXACTLY:
    [{"timestamp": start, "action": "delete_segment",
      "parameters": {"end_timestamp": end, "source": "auto_filler_removal"}}]
Meant to be merged into creative_planner.py as another automatic source,
same priority tier as auto-silence-removal (explicit user commands always
win over both).
"""

import os
import json

try:
    from brain.caption_generator import transcribe_words
except ImportError:
    from caption_generator import transcribe_words

FILLER_WORDS = {"um", "uh", "umm", "uhh", "erm", "hmm", "mhm", "huh"}

SPECS_DIR = os.path.join("data", "specs")


def detect_filler_words(video_path, model_size="base"):
    """
    Transcribes the video and returns only the words matching FILLER_WORDS,
    with their real timestamps.
    """
    all_words = transcribe_words(video_path, model_size)
    filler_hits = []
    for w in all_words:
        cleaned = w["word"].strip().lower().strip(".,!?")
        if cleaned in FILLER_WORDS:
            filler_hits.append(w)
    return filler_hits


def generate_filler_removal_commands(video_path, model_size="base"):
    """
    Main entry point. Returns a list of delete_segment commands, one per
    detected filler word, ready to merge into the creative plan.
    """
    filler_words = detect_filler_words(video_path, model_size)

    commands = []
    for w in filler_words:
        commands.append({
            "timestamp": round(w["start"], 2),
            "action": "delete_segment",
            "parameters": {
                "end_timestamp": round(w["end"], 2),
                "source": "auto_filler_removal",
            },
        })

    print(f"\n✅ Found {len(commands)} filler word(s) to remove.")
    return commands


if __name__ == "__main__":
    import sys
    test_video = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "raw", "clip3.mp4")
    commands = generate_filler_removal_commands(test_video)
    print(json.dumps(commands, indent=2))