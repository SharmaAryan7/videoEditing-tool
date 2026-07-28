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
    7. Caption alignment (new) - for each caption in timeline_spec.json,
                              samples the RENDERED audio at that caption's
                              window and flags it if there's no real audio
                              energy present — a proxy for "this caption is
                              displaying over silence," which usually means
                              a timestamp-remapping mistake, NOT a subtle
                              word-level mistiming issue (see the important
                              limitation noted below).

IMPORTANT LIMITATION ON CHECK 7 (flagged honestly, not oversold):
This pipeline does NOT run its own speech-to-text — captions are provided
by the user, by design (see brain/caption_parser.py). That means this check
can ONLY verify "is there audio happening during this caption's window,"
NOT "does the caption's TEXT actually match what's being said at that exact
moment." It will catch gross misalignment (e.g. a caption ending up over a
silent/cut section due to a remapping bug), but it cannot confirm word-level
sync. True forced-alignment verification would require adding real speech
timing analysis back into the pipeline specifically for this cross-check —
a real, separate piece of future work, not something this check secretly
does today.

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
import warnings

QC_REPORTS_DIR = os.path.join("data", "qc_reports")
TEMP_AUDIO_DIR = os.path.join("data", "qc_reports", "_temp_audio")

DURATION_TOLERANCE_SECONDS = 0.5   # matches executor.py's own drift-warning threshold
TARGET_VERTICAL_ASPECT = 9 / 16
ASPECT_TOLERANCE = 0.03            # ~3% wiggle room before flagging as "not vertical"
CAPTION_SILENCE_THRESH_DB = -40    # matches footage_analyzer's silence threshold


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


def check_caption_alignment(rendered_video_path, captions, silence_thresh_db=CAPTION_SILENCE_THRESH_DB):
    """
    For each caption, samples the RENDERED video's actual audio during that
    caption's [new_start, new_end] window and checks whether there's real
    audio energy present (i.e. NOT silence).

    This is a PROXY check, not a guarantee of correct word-level sync — see
    the module docstring's "IMPORTANT LIMITATION" note. It catches gross
    misalignment (a caption sitting over a silent/cut stretch), which is the
    most likely real bug this pipeline could introduce, given that timestamp
    remapping is the trickiest math in the whole system.
    """
    if not captions:
        return {"status": "PASS", "detail": "No captions to check."}

    from moviepy import VideoFileClip
    from pydub import AudioSegment

    os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
    temp_wav_path = os.path.join(TEMP_AUDIO_DIR, "qc_caption_audio_temp.wav")

    clip = VideoFileClip(rendered_video_path)
    if clip.audio is None:
        clip.close()
        return {
            "status": "WARN",
            "detail": "Rendered video has no audio track at all — cannot check caption alignment against audio.",
        }

    try:
        clip.audio.write_audiofile(temp_wav_path, logger=None)
    finally:
        clip.close()

    try:
        audio = AudioSegment.from_wav(temp_wav_path)
    finally:
        if os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)

    flagged = []
    for cap in captions:
        start_ms = int(cap["new_start"] * 1000)
        end_ms = int(cap["new_end"] * 1000)
        start_ms = max(0, start_ms)
        end_ms = min(len(audio), end_ms)

        if end_ms <= start_ms:
            flagged.append(
                f"Caption \"{cap['text'][:40]}\" at {cap['new_start']}s–{cap['new_end']}s has an "
                f"invalid/zero-length window in the rendered audio — check for an off-by-rounding bug."
            )
            continue

        window = audio[start_ms:end_ms]
        # dBFS on a fully silent (digital zero) segment is -inf; guard against that explicitly
        loudness = window.dBFS if window.rms > 0 else float("-inf")

        if loudness < silence_thresh_db:
            flagged.append(
                f"Caption \"{cap['text'][:40]}\" at {cap['new_start']}s–{cap['new_end']}s shows "
                f"{round(loudness, 1) if loudness != float('-inf') else 'total silence'} dBFS — "
                f"no real audio energy detected during this caption's window. Likely a timestamp "
                f"remapping issue, not just a quiet speaker."
            )

    if not flagged:
        return {
            "status": "PASS",
            "detail": f"All {len(captions)} caption(s) have real audio energy during their assigned window.",
        }
    return {
        "status": "WARN",
        "detail": f"{len(flagged)} of {len(captions)} caption(s) may be misaligned (displaying over silence).",
        "items": flagged,
    }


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

    captions = timeline_spec.get("captions", [])
    print(f"Checking caption alignment ({len(captions)} caption(s))...")
    checks["caption_alignment"] = check_caption_alignment(rendered_video_path, captions)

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
    SPECS_DIR = os.path.join("data", "specs")
    ANALYSIS_DIR = os.path.join("data", "analysis")
    OUTPUT_DIR = os.path.join("data", "output")

    timeline_spec_path = os.path.join(SPECS_DIR, "timeline_spec.json")
    rendered_video_path = os.path.join(OUTPUT_DIR, "clip3_final.mp4")
    source_analysis_path = os.path.join(ANALYSIS_DIR, "clip3_analysis.json")

    run_quality_checks(timeline_spec_path, rendered_video_path, source_analysis_path)