"""
caption_generator.py

PURPOSE:
Auto-generates captions directly from the video's audio, with word-level
timing — no user-provided .srt needed. This is the "do the hard work"
version: instead of you providing accurate timestamps, the tool transcribes
the speech itself and builds properly-timed, properly-grouped caption lines.

OUTPUT FORMAT MATCHES caption_parser.py EXACTLY:
    [{"start": seconds, "end": seconds, "text": "..."}]
This is deliberate — timeline_spec_builder.py's caption remapping and
executor.py's burn-in logic don't care whether captions came from a provided
.srt or were generated here. Same shape in, same behavior downstream,
already proven working.

ACCURACY — HONEST LIMITATION:
This uses Whisper's built-in word-level timestamps (word_timestamps=True).
This is good, but NOT perfect — word boundary timing can drift slightly,
especially with fast or overlapping speech. If real testing shows this
isn't accurate enough, the next step up is WhisperX (forced alignment via
wav2vec2), which is more accurate but adds real setup complexity (extra
model, per-language alignment weights). Building the simpler version first
and validating on real footage before deciding if that upgrade is needed.

GROUPING LOGIC:
Words are grouped into caption lines using two rules, whichever triggers
first:
    1. MAX_WORDS_PER_LINE reached (default 5, matches your caption spec's
       "3-5 words per line" rule)
    2. A natural pause between words exceeding PHRASE_BREAK_SECONDS is
       detected — this avoids awkwardly splitting mid-phrase even if the
       word count hasn't hit the max yet.

REQUIREMENTS:
    pip install openai-whisper
    FFmpeg must be installed as a real system command (see footage_analyzer.py's
    same requirement — this project already needs it for that reason).

Expected input:
    A video file path

Expected output:
    A list of caption dicts (same shape as caption_parser.parse_srt())
    Also saves a real .srt file to data/analysis/<clip>_generated_captions.srt
    so you can review/manually correct what was auto-generated if needed.
"""

import os
import json

ANALYSIS_DIR = os.path.join("data", "analysis")

MODEL_SIZE = "base"           # same tradeoff note as footage_analyzer: fast but less accurate than "small"/"medium"
MAX_WORDS_PER_LINE = 5
PHRASE_BREAK_SECONDS = 0.5    # a pause longer than this starts a new caption line


def _seconds_to_srt_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _group_words_into_captions(words, max_words=MAX_WORDS_PER_LINE, phrase_break=PHRASE_BREAK_SECONDS):
    """
    Groups Whisper's word-level output into caption line entries.
    `words` is a list of {"word": str, "start": float, "end": float}.
    """
    if not words:
        return []

    captions = []
    current_group = [words[0]]

    for prev_word, word in zip(words, words[1:]):
        gap = word["start"] - prev_word["end"]
        reached_max = len(current_group) >= max_words
        natural_break = gap >= phrase_break

        if reached_max or natural_break:
            captions.append(current_group)
            current_group = [word]
        else:
            current_group.append(word)

    if current_group:
        captions.append(current_group)

    caption_entries = []
    for group in captions:
        text = " ".join(w["word"].strip() for w in group).strip()
        if not text:
            continue
        caption_entries.append({
            "start": round(group[0]["start"], 2),
            "end": round(group[-1]["end"], 2),
            "text": text,
        })

    return caption_entries


def _save_as_srt(caption_entries, output_path):
    """Saves the generated captions as a real .srt file so they can be
    reviewed or manually corrected, same as any user-provided caption file."""
    lines = []
    for i, cap in enumerate(caption_entries, start=1):
        lines.append(str(i))
        lines.append(f"{_seconds_to_srt_timestamp(cap['start'])} --> {_seconds_to_srt_timestamp(cap['end'])}")
        lines.append(cap["text"])
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def transcribe_words(video_path, model_size=MODEL_SIZE):
    """
    Shared word-level transcription — used by both caption generation and
    filler_word_remover.py, so the (heavy) Whisper call only lives in one
    place. Returns a list of {"word": str, "start": float, "end": float}.
    """
    import whisper  # imported here, not at module top, so this heavy
                     # dependency is only loaded when actually needed

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    print(f"Loading Whisper model ('{model_size}')...")
    model = whisper.load_model(model_size)

    print("Transcribing with word-level timestamps... (this may take a while)")
    result = model.transcribe(video_path, word_timestamps=True, verbose=False)

    all_words = []
    for segment in result["segments"]:
        for word_info in segment.get("words", []):
            all_words.append({
                "word": word_info["word"],
                "start": word_info["start"],
                "end": word_info["end"],
            })
    return all_words


def generate_captions_from_audio(video_path, model_size=MODEL_SIZE, caption_mode="grouped"):
    """
    Main entry point. Transcribes the video's audio with word-level
    timestamps, and returns captions in the same {start, end, text} format
    caption_parser.py uses.

    caption_mode:
        "grouped"        (default) — words grouped into 3-5 word lines,
                          respecting natural speech pauses.
        "word_by_word"   — every word becomes its own caption entry, using
                          its REAL individual Whisper timestamp (not an
                          approximation from splitting a grouped line).
    """
    all_words = transcribe_words(video_path, model_size)

    if not all_words:
        print("⚠️  No speech detected — no captions generated.")
        return []

    if caption_mode == "word_by_word":
        print("Building word-by-word captions (real per-word timestamps)...")
        caption_entries = [
            {"start": round(w["start"], 2), "end": round(w["end"], 2), "text": w["word"].strip()}
            for w in all_words if w["word"].strip()
        ]
    else:
        print("Grouping words into caption lines...")
        caption_entries = _group_words_into_captions(all_words)

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    clip_name = os.path.splitext(os.path.basename(video_path))[0]
    srt_output_path = os.path.join(ANALYSIS_DIR, f"{clip_name}_generated_captions.srt")
    _save_as_srt(caption_entries, srt_output_path)

    print(f"\n✅ Generated {len(caption_entries)} caption line(s).")
    print(f"   Saved as .srt for review at: {srt_output_path}")

    return caption_entries


if __name__ == "__main__":
    import sys

    test_video = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "raw", "clip3.mp4")
    captions = generate_captions_from_audio(test_video)
    print(json.dumps(captions, indent=2))