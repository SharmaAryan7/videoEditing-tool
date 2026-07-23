"""
timeline_spec_builder.py

PURPOSE:
Converts the Creative Plan (which mixes real removals and abstract effect
commands, all on the ORIGINAL video's timeline) into a final, concrete
Timeline Spec the Executor can follow mechanically with zero interpretation.

Two real jobs happen here:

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

Expected output:
    data/specs/timeline_spec.json
"""

import os
import json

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
            # The original timestamp falls before this kept segment entirely,
            # meaning it was inside a removed range. Clamp to this segment's start.
            return round(new_time, 2), True  # True = was clamped/adjusted

        if segment["start"] <= original_time <= segment["end"]:
            new_time += (original_time - segment["start"])
            return round(new_time, 2), False

        # original_time is after this whole segment — add its full duration
        new_time += (segment["end"] - segment["start"])

    # Timestamp is after all kept segments (shouldn't normally happen)
    return round(new_time, 2), True


def build_timeline_spec(creative_plan_path):
    """
    Main entry point. Reads the creative plan and produces the final
    timeline spec, saved to data/specs/timeline_spec.json.
    """
    plan = load_json(creative_plan_path)

    total_duration = plan["video_duration_seconds"]
    all_commands = plan.get("commands", [])

    # Split commands into: real removals, effect commands, and unresolved
    # explicit cuts (no gap_end — flagged, not deleted)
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
            # "Remove everything before this timestamp" -> a removal range
            # from the very start of the video up to the timestamp.
            trim_point = max(0.0, min(cmd["timestamp"], total_duration))
            removal_ranges.append({"start": 0.0, "end": trim_point})
        elif action == "trim_end":
            # "Remove everything after this timestamp" -> a removal range
            # from the timestamp to the very end of the video.
            trim_point = max(0.0, min(cmd["timestamp"], total_duration))
            removal_ranges.append({"start": trim_point, "end": total_duration})
        else:
            effect_commands.append(cmd)

    segments_to_keep = build_segments_to_keep(total_duration, removal_ranges)

    # Remap every effect command's timestamp to the new, post-removal timeline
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

    # Also remap the editorial cut points, for consistency/future use
    for point in editorial_cut_points:
        new_time, was_clamped = map_original_time_to_new(
            point["original_timestamp"], segments_to_keep
        )
        point["new_timestamp"] = new_time
        point["timestamp_was_clamped"] = was_clamped

    new_total_duration = sum(s["end"] - s["start"] for s in segments_to_keep)

    timeline_spec = {
        "source_video": plan.get("source_video"),
        "original_duration_seconds": total_duration,
        "final_duration_seconds": round(new_total_duration, 2),
        "target_duration_seconds": plan.get("target_duration_seconds"),
        "segments_to_keep": segments_to_keep,
        "effects": remapped_effects,
        "editorial_cut_points": editorial_cut_points,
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

    return timeline_spec


if __name__ == "__main__":
    creative_plan_path = os.path.join(SPECS_DIR, "creative_plan.json")
    spec = build_timeline_spec(creative_plan_path)
    print(json.dumps(spec, indent=2))