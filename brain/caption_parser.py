"""
caption_parser.py

PURPOSE:
Parses a standard .srt caption file into a structured list of timed entries
(start, end, text) that the pipeline can work with. This is a standalone
utility — it doesn't know or care about silence removal, timestamp
remapping, or rendering. Those happen downstream (timeline_spec_builder.py
remaps these against segments_to_keep; executor.py burns them in).

.srt FORMAT (for reference):
    1
    00:00:01,000 --> 00:00:03,500
    This is the first caption line.

    2
    00:00:04,200 --> 00:00:06,000
    This is the second caption line.

Each block: an index number, a timecode range (HH:MM:SS,mmm), then one or
more lines of text, separated by a blank line.

Expected input:
    Path to a .srt file

Expected output:
    List of dicts: [{"start": float_seconds, "end": float_seconds, "text": str}, ...]
"""

import re


SRT_TIME_PATTERN = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)

# Optional embedded color tag, written automatically by the Streamlit UI's
# per-word color dropdowns (Tab 1) — not something a user needs to type by
# hand, but plain text either way, so it survives download/re-upload and
# manual editing without needing a special file format.
COLOR_TAG_PATTERN = re.compile(r"^<color:([a-zA-Z]+)>(.*)</color>$", re.DOTALL)


def _srt_timestamp_to_seconds(hours, minutes, seconds, milliseconds):
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(milliseconds) / 1000
    )


def parse_srt(srt_path):
    """
    Parses an .srt file and returns a list of caption entries:
    [{"start": seconds, "end": seconds, "text": "...", "color": str or None}]

    If a caption's text is wrapped in <color:NAME>...</color>, the tag is
    stripped and "color" is set to NAME. Plain captions with no tag get
    "color": None (fully backward compatible — existing files without any
    tags parse exactly as before).

    Text spanning multiple lines within one caption block is joined with
    a space. Blocks that don't match the expected format are skipped with
    a warning rather than crashing the whole parse — a malformed caption
    file shouldn't take down the whole pipeline.
    """
    import warnings

    if not srt_path or not srt_path.strip():
        raise ValueError("No .srt file path provided.")

    with open(srt_path, "r", encoding="utf-8-sig") as f:
        content = f.read()

    # Split into blocks separated by one or more blank lines
    raw_blocks = re.split(r"\n\s*\n", content.strip())

    captions = []
    for block in raw_blocks:
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        if len(lines) < 2:
            continue  # not enough lines to be a valid block

        # First line is usually the index number — skip it if present
        time_line_index = 0
        if lines[0].isdigit():
            time_line_index = 1

        if time_line_index >= len(lines):
            warnings.warn(f"Skipping malformed caption block (no time line): {block[:50]}...")
            continue

        match = SRT_TIME_PATTERN.search(lines[time_line_index])
        if not match:
            warnings.warn(f"Skipping malformed caption block (bad timecode): {block[:50]}...")
            continue

        start_seconds = _srt_timestamp_to_seconds(*match.groups()[0:4])
        end_seconds = _srt_timestamp_to_seconds(*match.groups()[4:8])

        text_lines = lines[time_line_index + 1:]
        text = " ".join(text_lines).strip()

        if not text:
            warnings.warn(f"Skipping caption block with no text at {start_seconds}s.")
            continue

        if end_seconds <= start_seconds:
            warnings.warn(
                f"Skipping caption block with invalid time range "
                f"({start_seconds}s -> {end_seconds}s): \"{text[:40]}\""
            )
            continue

        color = None
        color_match = COLOR_TAG_PATTERN.match(text)
        if color_match:
            color = color_match.group(1).lower()
            text = color_match.group(2).strip()

        captions.append({
            "start": round(start_seconds, 2),
            "end": round(end_seconds, 2),
            "text": text,
            "color": color,
        })

    return captions


if __name__ == "__main__":
    # Quick standalone test — point this at a real .srt file to test parsing
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python brain/caption_parser.py path/to/captions.srt")
        sys.exit(1)

    result = parse_srt(sys.argv[1])
    print(f"Parsed {len(result)} caption entries:\n")
    print(json.dumps(result, indent=2))