"""
style_matcher.py

PURPOSE:
The first real "Mode B" decision-making step — takes a reference video's
pacing profile (from reference_analyzer.py) and the raw footage's own
silence/duration data, and AUTOMATICALLY generates zoom/beat commands
timed to match that rhythm. This is what starts replacing "you specify
every timestamp" with "the tool decides based on real reference data."

WHY ZOOMS, NOT LITERAL CUTS:
A reference video's "shots" are usually different camera angles/scenes.
Your raw footage is often ONE continuous take — there's nothing to cut
TO. So instead of literal scene cuts, this simulates the reference's
rhythm through zoom-in/zoom-out "beats" at a matching frequency — the
same visual effect the master prompt's "camera movement" and "retention
system" sections describe (alternating zoom %, something changing every
1-2 seconds).

PLACEMENT LOGIC:
1. Compute how many beats the footage should have, based on the
   reference's cuts_per_minute rate applied to the footage's own duration.
2. Space beats evenly across the footage's duration.
3. Snap each beat to the nearest silence-gap boundary (within a small
   tolerance), if one exists nearby — placing a zoom exactly mid-word
   looks worse than placing it right as a natural pause begins/ends.
4. Alternate zoom_in / zoom_out for visual variety, matching the master
   prompt's "alternate zoom %" instruction.

OUTPUT FORMAT MATCHES prompt_enhancer.py'S COMMANDS EXACTLY:
    [{"timestamp": float, "action": "zoom_in"/"zoom_out", "parameters": {...}}]
This is deliberate — creative_planner.py's existing merge/conflict logic
(explicit user commands always override nearby automatic ones) can absorb
these with minimal changes, since it already handles exactly this pattern
for auto-silence-removal commands.

HONEST LIMITATIONS (flagged, not hidden):
    - This matches RHYTHM (how often something happens), not the
      reference's actual creative content or camera work. It has no idea
      WHAT the reference actually shows, only HOW OFTEN it changes.
    - If the reference has very few real cuts (e.g., a talking-head with
      minimal editing), this will generate correspondingly few beats —
      which is correct behavior, not a bug.
    - Beat placement is a simple evenly-spaced + snap-to-silence heuristic,
      not genuine creative judgment about which moments matter most in the
      raw footage's own content. That's a real, deeper problem for later.

Expected input:
    reference_profile_path: data/reference_analysis/<ref>_reference_profile.json
    footage_analysis_path: data/analysis/<clip>_analysis.json

Expected output:
    A list of command dicts, same shape prompt_enhancer.py produces —
    also saved to data/specs/auto_pacing_commands.json for inspection.
"""

import os
import json

try:
    from brain.sound_designer import pair_whoosh_with_zoom_commands
except ImportError:
    from sound_designer import pair_whoosh_with_zoom_commands

SPECS_DIR = os.path.join("data", "specs")

# How close (in seconds) a computed beat position needs to be to a real
# silence-gap boundary before we "snap" to it instead of using the raw
# evenly-spaced timestamp.
SNAP_TOLERANCE_SECONDS = 1.0

DEFAULT_ZOOM_DURATION = 0.5
DEFAULT_ZOOM_AMOUNT = 0.15

# DAMPENING (added after real testing showed 1:1 reference-rate matching
# feels repetitive/annoying): a reference's cut rate comes from switching
# between DIFFERENT camera shots. We're simulating rhythm by repeating the
# SAME zoom effect on ONE continuous take — those aren't equivalent, so we
# only apply a fraction of the reference's raw rate, not the full rate.
BEAT_DENSITY_DAMPENING = 0.45

# Only pair a whoosh with every Nth zoom beat, not every single one — real
# sound design is selective/for emphasis, not automatic on every cut. Also
# added after real testing: hearing the same sound on every beat felt
# repetitive fast.
WHOOSH_EVERY_NTH_BEAT = 3


def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required input file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_target_beat_count(footage_duration_seconds, cuts_per_minute, dampening=BEAT_DENSITY_DAMPENING):
    """
    Scales the reference's cut rate to the raw footage's own duration, then
    applies a dampening factor. Real testing showed the raw (undampened)
    rate feels too dense/repetitive when simulated via zoom beats on a
    single continuous take, versus the reference's actual different-shot
    cuts.
    """
    footage_minutes = footage_duration_seconds / 60
    raw_target = footage_minutes * cuts_per_minute
    target_beats = round(raw_target * dampening)
    return max(0, target_beats)


def snap_to_nearest_silence_boundary(timestamp, silence_gaps, used_boundaries, tolerance=SNAP_TOLERANCE_SECONDS):
    """
    If a silence gap's start or end falls within `tolerance` seconds of the
    given timestamp, returns that boundary instead. Otherwise returns the
    original timestamp unchanged.

    `used_boundaries` is a set of already-claimed boundary values — a
    boundary already used by an earlier beat is skipped, so multiple beats
    never collide onto the exact same timestamp (this was a real bug found
    during testing: dense beat counts + sparse silence gaps caused several
    beats to snap onto the same point).
    """
    best_boundary = None
    best_distance = tolerance

    for gap in silence_gaps:
        for boundary in (gap["start"], gap["end"]):
            if boundary in used_boundaries:
                continue
            distance = abs(boundary - timestamp)
            if distance < best_distance:
                best_distance = distance
                best_boundary = boundary

    return best_boundary if best_boundary is not None else timestamp


def generate_pacing_commands(reference_profile_path, footage_analysis_path):
    """
    Main entry point. Returns a list of auto-generated zoom commands sized
    and placed to match the reference's pacing rhythm on the raw footage.
    """
    reference_profile = load_json(reference_profile_path)
    footage_analysis = load_json(footage_analysis_path)

    cuts_per_minute = reference_profile.get("cuts_per_minute", 0)
    footage_duration = footage_analysis.get("duration_seconds", 0)
    silence_gaps = footage_analysis.get("silence_gaps", [])

    target_beats = compute_target_beat_count(footage_duration, cuts_per_minute)

    if target_beats == 0 or footage_duration <= 0:
        print("No beats to generate (reference has minimal cutting, or footage has no duration).")
        return []

    # Evenly space beats across the footage, avoiding the very start/end
    # (a beat at t=0.0 has nothing to "punch in" from)
    spacing = footage_duration / (target_beats + 1)
    raw_positions = [round(spacing * (i + 1), 2) for i in range(target_beats)]

    commands = []
    used_boundaries = set()
    for i, raw_ts in enumerate(raw_positions):
        snapped_ts = snap_to_nearest_silence_boundary(raw_ts, silence_gaps, used_boundaries)
        if snapped_ts != raw_ts:
            used_boundaries.add(snapped_ts)
        direction = "zoom_in" if i % 2 == 0 else "zoom_out"

        commands.append({
            "timestamp": snapped_ts,
            "action": direction,
            "parameters": {
                "duration_seconds": DEFAULT_ZOOM_DURATION,
                "zoom_amount": DEFAULT_ZOOM_AMOUNT,
                "source": "auto_pacing_match",  # flags this as automatic, not user-specified
            },
        })

    # Sound design: pair a synthesized whoosh with every zoom beat, matching
    # the master prompt's "Zoom -> Whoosh" rule. Reuses the existing
    # add_audio action, no new executor logic needed.
    whoosh_commands = pair_whoosh_with_zoom_commands(commands, every_nth=WHOOSH_EVERY_NTH_BEAT)
    commands = commands + whoosh_commands
    commands.sort(key=lambda cmd: cmd["timestamp"])

    os.makedirs(SPECS_DIR, exist_ok=True)
    output_path = os.path.join(SPECS_DIR, "auto_pacing_commands.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(commands, f, indent=2)

    print(f"\n✅ Generated {len(commands)} auto-pacing command(s) "
          f"({len(whoosh_commands)} zoom beats + {len(whoosh_commands)} paired whooshes), "
          f"matching {cuts_per_minute} cuts/min from reference.")
    print(f"   Saved to {output_path}")

    return commands


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python brain/style_matcher.py <reference_profile.json> <footage_analysis.json>")
        sys.exit(1)

    commands = generate_pacing_commands(sys.argv[1], sys.argv[2])
    print(json.dumps(commands, indent=2))