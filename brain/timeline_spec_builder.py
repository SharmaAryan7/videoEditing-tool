"""
timeline_spec_builder.py

PURPOSE:
Converts the Creative Plan (which mixes real removals and abstract effect
commands, all on the ORIGINAL video's timeline) into a final, concrete
Timeline Spec the Executor can follow mechanically with zero interpretation.

Three real jobs happen here:

1. SEGMENT CALCULATION
   Silence-removal "cut" commands (the ones with a gap_end), and now also
   trim_start / trim_end commands, get treated as real deletions. This stage
   inverts those against the full video duration to produce a final list of
   segments to actually KEEP.

2. TIMESTAMP REMAPPING
   Once segments are removed, everything after a removed gap shifts earlier
   in the final video. Every remaining effect command (zoom_in, add_audio,
   etc.) gets a "new_timestamp" calculated to match its correct position in
   the FINAL, shortened timeline — not just its original position.

3. CAPTION REMAPPING (new)
   If a captions file (.srt) is provided, each caption's start/end gets
   remapped the same way effects are — using the same map_original_time_to_new
   function. A caption is DROPPED entirely if, after remapping, its start
   and end collapse to the same point (meaning the entire caption fell
   inside a removed silence gap / trim range — that audio no longer exists
   in the output, so the caption has nothing to caption). A caption that
   partially overlaps a removed range is kept but its edges are clamped to
   whatever survived, rather than guessing.

TRIM HANDLING:
trim_start at timestamp t means "remove everything before t" -> converted to
a removal range {start: 0.0, end: t}.
trim_end at timestamp t means "remove everything after t" -> converted to a
removal range {start: t, end: total_duration}.
These are added to the same removal_ranges list as silence-gap cuts, so the
existing interval-merge logic in build_segments_to_keep handles them (and
any overlap with silence gaps or other trims) with no special-casing needed.
trim_start/trim_end are therefore NEVER passed through as effect commands —
they never reach the executor as windowed effects, since they aren't a
"do something to a slice of kept footage" operation, they're a "this footage
is not kept at all" decision, same category as a silence-gap cut.
Timestamps are clamped into [0, total_duration] defensively in case Gemini
or the user gives an out-of-range value; this is never a silent guess about
WHAT to trim, only a safety clamp on a timestamp that's already given.

KNOWN ASSUMPTION (flagged on purpose, not hidden):
Explicit "cut" commands WITHOUT a gap_end (i.e. not auto-silence-removal)
are NOT deleted from the footage — we don't know what range they'd cover,
and inventing one would be a silent guess. These are instead recorded as
"editorial_cut_points" for future multi-clip logic, and otherwise ignored
for now since this prototype works with a single source clip.

Expected input:
    data/specs/creative_plan.json
    (optional) path to a .srt captions file

Expected output:
    data/specs/timeline_spec.json
"""

import os
import json

try:
    from brain.caption_parser import parse_srt
except ImportError:
    from caption_parser import parse_srt

SPECS_DIR = os.path.join("data", "specs")


def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required input file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_segments_to_keep(total_duration, removal_ranges):
    """
    Given the full video duration and a list of {start, end} ranges to remove,
    returns the inverse: a sorted list of {start, end} segments to KEEP.
    """
    if not removal_ranges:
        return [{"start": 0.0, "end": round(total_duration, 2)}]

    # Sort removals by start time, just in case they arrive out of order
    sorted_removals = sorted(removal_ranges, key=lambda r: r["start"])

    segments_to_keep = []
    cursor = 0.0

    for removal in sorted_removals:
        if removal["start"] > cursor:
            segments_to_keep.append({
                "start": round(cursor, 2),
                "end": round(removal["start"], 2),
            })
        cursor = max(cursor, removal["end"])

    if cursor < total_duration:
        segments_to_keep.append({
            "start": round(cursor, 2),
            "end": round(total_duration, 2),
        })

    # Drop any zero-or-negative-length segments (can happen with overlapping removals)
    segments_to_keep = [s for s in segments_to_keep if s["end"] > s["start"]]

    return segments_to_keep


def map_original_time_to_new(original_time, segments_to_keep):
    """
    Converts a timestamp from the ORIGINAL video into its equivalent position
    in the FINAL (post-removal) timeline, by summing the duration of all kept
    segments that occur before it.

    If the original_time falls INSIDE a removed range (no kept segment
    contains it), it gets clamped to the start of the next kept segment,
    and this is flagged in the return value so it's never silent.
    """
    new_time = 0.0

    for segment in segments_to_keep:
        if original_time < segment["start"]:
            return round(new_time, 2), True

        if segment["start"] <= original_time <= segment["end"]:
            new_time += (original_time - segment["start"])
            return round(new_time, 2), False

        new_time += (segment["end"] - segment["start"])

    return round(new_time, 2), True


def remap_captions(captions, segments_to_keep):
    """
    Remaps each caption's start/end onto the post-removal timeline.
    Drops any caption whose remapped start and end collapse to the same
    point (i.e. the caption's entire original window fell inside a removed
    range — there's no surviving audio/video left for it to caption).
    Keeps and clamps captions that only partially overlap a removed range.

    Preserves any "color" field on each caption (used for per-word colored
    captions) — this stage only ever touches timing, never caption content
    or styling.
    """
    remapped = []
    dropped = []

    for cap in captions:
        new_start, start_clamped = map_original_time_to_new(cap["start"], segments_to_keep)
        new_end, end_clamped = map_original_time_to_new(cap["end"], segments_to_keep)

        if new_end <= new_start:
            dropped.append({**cap, "reason": "Entire caption window fell inside a removed range."})
            continue

        remapped.append({
            "original_start": cap["start"],
            "original_end": cap["end"],
            "new_start": new_start,
            "new_end": new_end,
            "text": cap["text"],
            "color": cap.get("color"),
            "was_clamped": start_clamped or end_clamped,
        })

    return remapped, dropped


def build_timeline_spec(creative_plan_path, captions_file_path=None):
    """
    Main entry point. Reads the creative plan (and optionally a .srt
    captions file) and produces the final timeline spec, saved to
    data/specs/timeline_spec.json.
    """
    plan = load_json(creative_plan_path)

    total_duration = plan["video_duration_seconds"]
    all_commands = plan.get("commands", [])

    removal_ranges = []
    effect_commands = []
    editorial_cut_points = []

    for cmd in all_commands:
        action = cmd["action"]

        if action == "cut" and "gap_end" in cmd.get("parameters", {}):
            removal_ranges.append({
                "start": cmd["timestamp"],
                "end": cmd["parameters"]["gap_end"],
            })
        elif action == "cut":
            editorial_cut_points.append({
                "original_timestamp": cmd["timestamp"],
                "note": "Explicit cut with no defined range — not deleted. "
                        "Reserved for future multi-clip logic.",
            })
        elif action == "trim_start":
            trim_point = max(0.0, min(cmd["timestamp"], total_duration))
            removal_ranges.append({"start": 0.0, "end": trim_point})
        elif action == "trim_end":
            trim_point = max(0.0, min(cmd["timestamp"], total_duration))
            removal_ranges.append({"start": trim_point, "end": total_duration})
        elif action == "delete_segment":
            start = max(0.0, min(cmd["timestamp"], total_duration))
            end = max(start, min(cmd.get("parameters", {}).get("end_timestamp", start), total_duration))
            removal_ranges.append({"start": start, "end": end})
        else:
            effect_commands.append(cmd)

    segments_to_keep = build_segments_to_keep(total_duration, removal_ranges)

    remapped_effects = []
    for cmd in effect_commands:
        new_time, was_clamped = map_original_time_to_new(cmd["timestamp"], segments_to_keep)
        remapped_effects.append({
            "action": cmd["action"],
            "original_timestamp": cmd["timestamp"],
            "new_timestamp": new_time,
            "parameters": cmd.get("parameters", {}),
            "timestamp_was_clamped": was_clamped,
        })

    for point in editorial_cut_points:
        new_time, was_clamped = map_original_time_to_new(
            point["original_timestamp"], segments_to_keep
        )
        point["new_timestamp"] = new_time
        point["timestamp_was_clamped"] = was_clamped

    remapped_captions = []
    dropped_captions = []
    if captions_file_path:
        raw_captions = parse_srt(captions_file_path)
        remapped_captions, dropped_captions = remap_captions(raw_captions, segments_to_keep)

    new_total_duration = sum(s["end"] - s["start"] for s in segments_to_keep)

    timeline_spec = {
        "source_video": plan.get("source_video"),
        "original_duration_seconds": total_duration,
        "final_duration_seconds": round(new_total_duration, 2),
        "target_duration_seconds": plan.get("target_duration_seconds"),
        "segments_to_keep": segments_to_keep,
        "effects": remapped_effects,
        "editorial_cut_points": editorial_cut_points,
        "captions": remapped_captions,
        "captions_dropped": dropped_captions,
        "general_instructions": plan.get("general_instructions", ""),
        "unmapped_instructions": plan.get("unmapped_instructions", []),
    }

    os.makedirs(SPECS_DIR, exist_ok=True)
    output_path = os.path.join(SPECS_DIR, "timeline_spec.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(timeline_spec, f, indent=2)

    print(f"\n✅ Timeline spec saved to {output_path}")
    print(f"   Segments to keep: {len(segments_to_keep)}")
    print(f"   Effects remapped: {len(remapped_effects)}")
    print(f"   Original duration: {total_duration}s → Final duration: {round(new_total_duration, 2)}s")
    if editorial_cut_points:
        print(f"   ⚠️  {len(editorial_cut_points)} explicit cut(s) flagged but not deleted (see editorial_cut_points)")
    if captions_file_path:
        print(f"   Captions kept: {len(remapped_captions)}, dropped: {len(dropped_captions)}")

    return timeline_spec


if __name__ == "__main__":
    creative_plan_path = os.path.join(SPECS_DIR, "creative_plan.json")

    # Optional: test caption remapping by pointing this at the sample .srt
    # (or your real one, once you have it). Leave as None to skip captions
    # entirely — everything else behaves exactly as before.
    test_captions_path = os.path.join("data", "raw", "sample_captions.srt")
    captions_arg = test_captions_path if os.path.exists(test_captions_path) else None

    spec = build_timeline_spec(creative_plan_path, captions_file_path=captions_arg)
    print(json.dumps(spec, indent=2))