"""
creative_planner.py

PURPOSE (Mode 1 only — no independent creative judgment yet):
Merges two existing structured inputs into one final, conflict-resolved plan:
  1. The user's explicit commands (from prompt_enhancer.py)
  2. Real silence gaps detected in the footage (from footage_analyzer.py)

The only real "decision" this stage makes: if the user asked for automatic
silence removal, it expands that into concrete cut commands at the actual
detected gap timestamps — but if the user gave an explicit command near one
of those gaps, the user's explicit instruction wins (not overwritten).

SCOPE NOTE:
This version assumes a SINGLE clip as input. Multi-clip ordering/sequencing
is not yet handled and will need a real decision later (upload order? explicit
prompt instructions? something else?) — deferred on purpose, not an oversight.

Expected input:
    - data/specs/enhanced_prompt.json   (from prompt_enhancer.py)
    - data/analysis/<clip>_analysis.json (from footage_analyzer.py)

Expected output:
    - data/specs/creative_plan.json
"""

import os
import json

SPECS_DIR = os.path.join("data", "specs")
ANALYSIS_DIR = os.path.join("data", "analysis")

# If a silence gap's start time falls within this many seconds of an explicit
# user command's timestamp, we treat it as "the user already handled this"
# and skip auto-generating a silence cut there.
CONFLICT_BUFFER_SECONDS = 1.0


def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required input file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def has_nearby_explicit_command(gap_start, explicit_commands, buffer=CONFLICT_BUFFER_SECONDS):
    """Checks if any explicit user command is close enough to this silence gap
    that we should defer to the user's instruction instead of auto-cutting."""
    for cmd in explicit_commands:
        if abs(cmd["timestamp"] - gap_start) <= buffer:
            return True
    return False


def expand_silence_removal(silence_gaps, explicit_commands):
    """
    Converts detected silence gaps into concrete 'cut' commands, skipping any
    gap that conflicts with an explicit user command nearby.
    """
    expanded_commands = []
    skipped_gaps = []

    for gap in silence_gaps:
        if has_nearby_explicit_command(gap["start"], explicit_commands):
            skipped_gaps.append(gap)
            continue

        expanded_commands.append({
            "timestamp": gap["start"],
            "action": "cut",
            "parameters": {
                "reason": "auto_silence_removal",
                "gap_end": gap["end"],
                "gap_duration": gap["duration"],
            },
        })

    return expanded_commands, skipped_gaps


def build_creative_plan(enhanced_prompt_path, footage_analysis_path):
    """
    Main entry point. Merges the enhanced prompt's commands with real silence
    data, resolves conflicts, and saves the final creative plan.
    """
    enhanced_prompt = load_json(enhanced_prompt_path)
    footage_analysis = load_json(footage_analysis_path)

    explicit_commands = enhanced_prompt.get("commands", [])
    silence_gaps = footage_analysis.get("silence_gaps", [])

    # Check if the user asked for silence removal anywhere in their commands
    # or general instructions
    wants_silence_removal = any(
        cmd["action"] == "remove_silence" for cmd in explicit_commands
    )
    general_text = enhanced_prompt.get("general_instructions", "").lower()
    if "silence" in general_text or "dead air" in general_text:
        wants_silence_removal = True

    auto_silence_commands = []
    skipped_gaps = []
    if wants_silence_removal:
        # Remove the placeholder "remove_silence" command itself before merging,
        # since we're replacing it with real concrete cut commands
        explicit_commands = [
            cmd for cmd in explicit_commands if cmd["action"] != "remove_silence"
        ]
        auto_silence_commands, skipped_gaps = expand_silence_removal(
            silence_gaps, explicit_commands
        )

    # Merge and sort everything by timestamp
    final_commands = explicit_commands + auto_silence_commands
    final_commands.sort(key=lambda cmd: cmd["timestamp"])

    creative_plan = {
        "source_video": footage_analysis.get("video_path"),
        "video_duration_seconds": footage_analysis.get("duration_seconds"),
        "target_duration_seconds": enhanced_prompt.get("target_duration_seconds"),
        "general_instructions": enhanced_prompt.get("general_instructions", ""),
        "commands": final_commands,
        "unmapped_instructions": enhanced_prompt.get("unmapped_instructions", []),
        "silence_gaps_skipped_due_to_conflict": skipped_gaps,
    }

    os.makedirs(SPECS_DIR, exist_ok=True)
    output_path = os.path.join(SPECS_DIR, "creative_plan.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(creative_plan, f, indent=2)

    print(f"\n✅ Creative plan saved to {output_path}")
    print(f"   Total commands: {len(final_commands)}")
    if skipped_gaps:
        print(f"   Skipped {len(skipped_gaps)} silence gap(s) due to user command conflict")

    return creative_plan


if __name__ == "__main__":
    # Test run — adjust these paths to match your actual generated files
    enhanced_prompt_path = os.path.join(SPECS_DIR, "enhanced_prompt.json")
    footage_analysis_path = os.path.join(ANALYSIS_DIR, "clip3_analysis.json")

    plan = build_creative_plan(enhanced_prompt_path, footage_analysis_path)
    print(json.dumps(plan, indent=2))