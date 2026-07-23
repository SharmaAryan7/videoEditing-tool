"""
quality_checks.py

PURPOSE (the "Quality" half of the Quality & Learning stage):
Runs automated sanity checks on a RENDERED video against the timeline_spec
that was supposed to produce it, and surfaces anything a human should look
at before this goes out to a client. This is a safety net, not a creative
judge — it doesn't grade the edit, it checks for things that would be
obviously broken or that the pipeline itself already flagged as uncertain.

("Learning" — i.e. feeding QC results back to improve future runs — is not
built yet. This module only produces a report for a human to read.)

CHECKS PERFORMED:
    1. File integrity      - does the rendered file exist and open as a
                              valid video? Can frames be read from the
                              start, middle, and end without error?
    2. Duration accuracy    - does the rendered duration match
                              timeline_spec's final_duration_seconds
                              (within tolerance)? A mismatch here usually
                              means a speed_up/slow_down effect changed a
                              segment's length (see executor.py's own
                              documented drift warning).
    3. Target duration      - if the user specified a target_duration_seconds,
                              is the final render at or under it? (Reels/
                              Shorts are usually capped, not just targeted.)
    4. Aspect ratio         - is the output vertical (9:16, the format this
                              tool is scoped to)? Flags anything else.
    5. Audio presence       - if the SOURCE clip had audio (per the footage
                              analysis), does the RENDERED clip still have
                              audio? Catches audio silently getting dropped.
    6. Manual-review items  - surfaces anything upstream stages already
                              flagged as uncertain rather than auto-handling:
                              unmapped_instructions (prompt_enhancer couldn't
                              map them) and editorial_cut_points (explicit
                              cuts timeline_spec_builder didn't delete,
                              per its own documented assumption).

Each check reports one of: PASS, WARN, FAIL.
    FAIL = something is objectively broken (file won't open, no video track)
    WARN = not broken, but worth a human's attention before shipping
    PASS = nothing to flag

Expected input:
    timeline_spec_path : data/specs/timeline_spec.json
    rendered_video_path: the actual output file executor.py produced
    source_analysis_path (optional): data/analysis/<clip>_analysis.json,
        used only for the audio-presence check. If omitted, that check is
        skipped (not failed) since it can't be verified.

Expected output:
    A JSON report saved to data/qc_reports/<clip>_qc_report.json, plus a
    printed human-readable summary.
"""

import os
import json

QC_REPORTS_DIR = os.path.join("data", "qc_reports")

DURATION_TOLERANCE_SECONDS = 0.5   # matches executor.py's own drift-warning threshold
TARGET_VERTICAL_ASPECT = 9 / 16
ASPECT_TOLERANCE = 0.03            # ~3% wiggle room before flagging as "not vertical"


def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required input file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_file_integrity(rendered_video_path):
    """Confirms the file exists, opens, and frames can be read from three points."""
    if not os.path.exists(rendered_video_path):
        return {
            "status": "FAIL",
            "detail": f"Rendered file not found: {rendered_video_path}",
        }

    from moviepy import VideoFileClip
    try:
        clip = VideoFileClip(rendered_video_path)
    except Exception as e:
        return {"status": "FAIL", "detail": f"File exists but could not be opened as video: {e}"}

    try:
        duration = clip.duration
        if not duration or duration <= 0:
            clip.close()
            return {"status": "FAIL", "detail": f"Video reports invalid duration: {duration}"}

        sample_points = [0.0, duration / 2, max(0.0, duration - 0.05)]
        for t in sample_points:
            try:
                clip.get_frame(t)
            except Exception as e:
                clip.close()
                return {"status": "FAIL", "detail": f"Could not read frame at t={round(t, 2)}s: {e}"}

        result = {
            "status": "PASS",
            "detail": "File opens and frames are readable at start, middle, and end.",
            "duration_seconds": round(duration, 2),
            "resolution": list(clip.size),
            "has_audio": clip.audio is not None,
        }
    finally:
        clip.close()

    return result


def check_duration_accuracy(rendered_duration, expected_final_duration):
    if expected_final_duration is None:
        return {"status": "WARN", "detail": "timeline_spec has no final_duration_seconds to compare against."}

    diff = abs(rendered_duration - expected_final_duration)
    if diff <= DURATION_TOLERANCE_SECONDS:
        return {
            "status": "PASS",
            "detail": f"Rendered duration {rendered_duration}s matches expected {expected_final_duration}s.",
        }
    return {
        "status": "WARN",
        "detail": (
            f"Rendered duration {rendered_duration}s differs from timeline_spec's "
            f"expected {expected_final_duration}s by {round(diff, 2)}s (tolerance is "
            f"{DURATION_TOLERANCE_SECONDS}s). Likely caused by a speed_up/slow_down "
            f"effect changing a segment's length — see executor.py's documented "
            f"timestamp-drift limitation."
        ),
    }


def check_target_duration(rendered_duration, target_duration_seconds):
    if target_duration_seconds is None:
        return {"status": "PASS", "detail": "No target_duration_seconds was specified — nothing to check."}

    if rendered_duration <= target_duration_seconds:
        return {
            "status": "PASS",
            "detail": f"Rendered duration {rendered_duration}s is within the {target_duration_seconds}s target.",
        }
    return {
        "status": "WARN",
        "detail": (
            f"Rendered duration {rendered_duration}s EXCEEDS the requested "
            f"{target_duration_seconds}s target by {round(rendered_duration - target_duration_seconds, 2)}s. "
            f"Nothing upstream currently trims to a hard target — this is a known gap, not a bug."
        ),
    }


def check_aspect_ratio(resolution):
    width, height = resolution
    if height == 0:
        return {"status": "FAIL", "detail": "Video height is 0 — cannot compute aspect ratio."}

    ratio = width / height
    if abs(ratio - TARGET_VERTICAL_ASPECT) <= ASPECT_TOLERANCE:
        return {"status": "PASS", "detail": f"Resolution {width}x{height} is vertical (9:16), as expected for Reels/Shorts."}
    return {
        "status": "WARN",
        "detail": (
            f"Resolution {width}x{height} (ratio {round(ratio, 3)}) is not 9:16 vertical. "
            f"This tool is scoped to vertical Reels/Shorts output — check the source footage's "
            f"orientation/crop."
        ),
    }


def check_audio_presence(rendered_has_audio, source_analysis):
    if source_analysis is None:
        return {"status": "WARN", "detail": "No source footage analysis provided — cannot verify audio wasn't dropped."}

    source_had_audio = source_analysis.get("has_audio", False)
    if not source_had_audio:
        return {"status": "PASS", "detail": "Source clip had no audio track — nothing to lose."}

    if rendered_has_audio:
        return {"status": "PASS", "detail": "Source had audio and rendered output still has audio."}
    return {
        "status": "FAIL",
        "detail": "Source clip had an audio track, but the rendered output has NONE. Audio was lost somewhere in the pipeline.",
    }


def check_manual_review_items(timeline_spec):
    unmapped = timeline_spec.get("unmapped_instructions", [])
    editorial_cuts = timeline_spec.get("editorial_cut_points", [])

    items = []
    for instruction in unmapped:
        items.append(f"Unmapped instruction (prompt_enhancer couldn't map it to an action): \"{instruction}\"")
    for cut in editorial_cuts:
        items.append(
            f"Explicit cut at original t={cut.get('original_timestamp')}s (new t={cut.get('new_timestamp')}s) "
            f"was flagged but NOT deleted from the footage — no range was given for it. Review manually."
        )

    if not items:
        return {"status": "PASS", "detail": "No unmapped instructions or unresolved editorial cuts."}
    return {"status": "WARN", "detail": f"{len(items)} item(s) need manual review.", "items": items}


def run_quality_checks(timeline_spec_path, rendered_video_path, source_analysis_path=None, output_report_path=None):
    """
    Main entry point. Runs every check above and saves a combined report.
    Never raises on a failed CHECK (that's the point of QC) — only raises
    if the input files themselves can't be loaded.
    """
    timeline_spec = load_json(timeline_spec_path)
    source_analysis = load_json(source_analysis_path) if source_analysis_path and os.path.exists(source_analysis_path) else None

    checks = {}

    print("Checking file integrity...")
    checks["file_integrity"] = check_file_integrity(rendered_video_path)

    if checks["file_integrity"]["status"] == "FAIL":
        # Nothing else can be meaningfully checked without a readable file.
        overall_status = "FAIL"
        report = {
            "rendered_video": rendered_video_path,
            "overall_status": overall_status,
            "checks": checks,
        }
        _save_and_print(report, rendered_video_path, output_report_path)
        return report

    rendered_duration = checks["file_integrity"]["duration_seconds"]
    resolution = checks["file_integrity"]["resolution"]
    rendered_has_audio = checks["file_integrity"]["has_audio"]

    print("Checking duration accuracy...")
    checks["duration_accuracy"] = check_duration_accuracy(rendered_duration, timeline_spec.get("final_duration_seconds"))

    print("Checking against target duration...")
    checks["target_duration"] = check_target_duration(rendered_duration, timeline_spec.get("target_duration_seconds"))

    print("Checking aspect ratio...")
    checks["aspect_ratio"] = check_aspect_ratio(resolution)

    print("Checking audio presence...")
    checks["audio_presence"] = check_audio_presence(rendered_has_audio, source_analysis)

    print("Checking for flagged manual-review items...")
    checks["manual_review_items"] = check_manual_review_items(timeline_spec)

    statuses = [c["status"] for c in checks.values()]
    if "FAIL" in statuses:
        overall_status = "FAIL"
    elif "WARN" in statuses:
        overall_status = "WARN"
    else:
        overall_status = "PASS"

    report = {
        "rendered_video": rendered_video_path,
        "overall_status": overall_status,
        "checks": checks,
    }

    _save_and_print(report, rendered_video_path, output_report_path)
    return report


def _save_and_print(report, rendered_video_path, output_report_path):
    os.makedirs(QC_REPORTS_DIR, exist_ok=True)
    if output_report_path is None:
        clip_name = os.path.splitext(os.path.basename(rendered_video_path))[0]
        output_report_path = os.path.join(QC_REPORTS_DIR, f"{clip_name}_qc_report.json")

    with open(output_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"QC REPORT — Overall status: {report['overall_status']}")
    print(f"{'=' * 60}")
    for name, result in report["checks"].items():
        icon = {"PASS": "✅", "WARN": "⚠️ ", "FAIL": "❌"}.get(result["status"], "?")
        print(f"{icon} {name}: {result['detail']}")
        if "items" in result:
            for item in result["items"]:
                print(f"      - {item}")
    print(f"\nFull report saved to {output_report_path}")


if __name__ == "__main__":
    # Test run — adjust these paths to match your actual generated files
    SPECS_DIR = os.path.join("data", "specs")
    ANALYSIS_DIR = os.path.join("data", "analysis")
    OUTPUT_DIR = os.path.join("data", "output")

    timeline_spec_path = os.path.join(SPECS_DIR, "timeline_spec.json")
    rendered_video_path = os.path.join(OUTPUT_DIR, "clip3_final.mp4")
    source_analysis_path = os.path.join(ANALYSIS_DIR, "clip3_analysis.json")

    run_quality_checks(timeline_spec_path, rendered_video_path, source_analysis_path)