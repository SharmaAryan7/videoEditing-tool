"""
main.py

PURPOSE:
Orchestrates the full pipeline end-to-end so you don't have to manually run
each brain/ script and hand-edit paths between steps:

    0. workspace cleanup   -> wipes leftover files from the PREVIOUS run
                               (data/analysis, data/specs, data/output,
                               data/qc_reports) so the folder never piles up.
                               We don't keep history yet (no database), so
                               this is our temporary "clean slate every run"
                               approach. Your raw uploads (data/raw/) are
                               NEVER touched by this step.
    1. footage_analyzer   -> data/analysis/<clip>_analysis.json
    2. prompt_enhancer    -> data/specs/enhanced_prompt.json
    3. creative_planner   -> data/specs/creative_plan.json
    4. timeline_spec_builder -> data/specs/timeline_spec.json
                               (now also remaps captions, if --captions given)
    5. executor           -> data/output/<clip>_final.mp4
                               (now also burns in captions, if provided)
    6. quality_checks     -> data/qc_reports/<clip>_qc_report.json

Each stage's output file is exactly what the next stage expects as input —
this script just calls them in order and passes the right paths along,
matching each module's existing function signature.

USAGE:
    python main.py --video data/raw/clip3.mp4 --prompt "at 2 seconds add a quick zoom in..."
    python main.py --video data/raw/clip3.mp4 --prompt-file my_prompt.txt
    python main.py --video data/raw/clip3.mp4 --prompt "..." --captions data/raw/clip3.srt
    python main.py --video data/raw/clip3.mp4 --prompt "..." --skip-render
    python main.py --video data/raw/clip3.mp4 --prompt "..." --skip-cleanup

    Multiple clips (joined in the order given, before the rest of the
    pipeline runs on the combined result — see executor/clip_sequencer.py):
    python main.py --video data/raw/clip1.mp4 data/raw/clip2.mp4 --prompt "..."

    Reference-video style matching (analyzes the reference's cut rhythm and
    auto-generates zoom beats to match it on the raw footage — see
    brain/reference_analyzer.py and brain/style_matcher.py):
    python main.py --video data/raw/clip3.mp4 --prompt "..." --reference data/raw/clip4.mp4

FLAGS:
    --video PATH          Required. Path to the raw source clip.
    --prompt TEXT          The casual editing instructions, as a string.
    --prompt-file PATH      Same as --prompt, but read from a text file
                            (use this for long/multi-line prompts).
    --captions PATH         Optional. Path to a .srt captions file. If given,
                            captions are remapped to the edited timeline and
                            burned into the final render.
    --skip-render           Run stages 1-4 only and stop before executor.py.
                            Useful for reviewing timeline_spec.json before
                            committing to a render.
    --skip-cleanup          Don't wipe previous run's intermediate files
                            before starting. Use this if you want to inspect
                            a previous run's output before it's overwritten.
    --output PATH           Optional. Custom path for the final rendered video
                            (default: data/output/<clip>_final.mp4).

Exactly one of --prompt / --prompt-file is required.

NOTE: prompt_enhancer.py needs a GEMINI_API_KEY in a .env file at the repo
root. If it's missing, this script will stop with a clear error before
wasting time on later stages.
"""

import os
import sys
import argparse

try:
    from config.workspace_manager import clear_workspace
except ImportError:
    from workspace_manager import clear_workspace

from executor.clip_sequencer import sequence_clips
from brain.footage_analyzer import analyze_footage, ANALYSIS_DIR
from brain.reference_analyzer import analyze_reference_video, REFERENCE_ANALYSIS_DIR
from brain.style_matcher import generate_pacing_commands
from config.feature_backlog import log_unmapped_requests
from brain.prompt_enhancer import enhance_prompt, SPECS_DIR as ENHANCER_SPECS_DIR
from brain.creative_planner import build_creative_plan
from brain.timeline_spec_builder import build_timeline_spec

SPECS_DIR = os.path.join("data", "specs")


def parse_args():
    parser = argparse.ArgumentParser(description="Run the full video-editing pipeline end-to-end.")
    parser.add_argument("--video", required=True, nargs="+",
                         help="Path(s) to the raw source clip(s), in sequence order. "
                              "One path = single clip. Multiple paths = joined in the "
                              "order given, e.g. --video data/raw/clip1.mp4 data/raw/clip2.mp4")
    parser.add_argument("--prompt", help="Casual editing instructions as a plain string.")
    parser.add_argument("--prompt-file", help="Path to a text file containing the editing instructions.")
    parser.add_argument("--captions", help="Path to a .srt captions file (optional).")
    parser.add_argument("--reference", help="Path to a reference video (optional). If given, its cut "
                                              "rhythm is analyzed and matched via auto-generated zoom beats.")
    parser.add_argument("--skip-render", action="store_true",
                         help="Stop after building timeline_spec.json; don't run the executor.")
    parser.add_argument("--skip-cleanup", action="store_true",
                         help="Don't wipe previous run's intermediate files before starting.")
    parser.add_argument("--output", help="Custom output path for the final rendered video.")
    args = parser.parse_args()

    if not args.prompt and not args.prompt_file:
        parser.error("You must provide either --prompt or --prompt-file.")
    if args.prompt and args.prompt_file:
        parser.error("Provide only one of --prompt or --prompt-file, not both.")
    if args.captions and not os.path.exists(args.captions):
        parser.error(f"Captions file not found: {args.captions}")
    if args.reference and not os.path.exists(args.reference):
        parser.error(f"Reference video not found: {args.reference}")

    return args


def load_prompt_text(args):
    if args.prompt_file:
        if not os.path.exists(args.prompt_file):
            raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            return f.read()
    return args.prompt


def banner(step_number, title):
    print(f"\n{'=' * 60}")
    print(f"STEP {step_number}: {title}")
    print(f"{'=' * 60}")


def run_pipeline(args):
    for path in args.video:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Video file not found: {path}")

    # ---- Step 0: Workspace Cleanup ----
    if not args.skip_cleanup:
        banner(0, "Clearing previous run's intermediate files")
        clear_workspace(clear_raw=False)
    else:
        print("\n(--skip-cleanup set — leaving previous run's files in place)")

    # ---- Step 0.5: Clip Sequencing (only runs if multiple clips given) ----
    if len(args.video) > 1:
        banner("0.5", f"Sequencing {len(args.video)} clips into one combined video")
        video_path, boundaries = sequence_clips(args.video, job_name="job")
        print(f"Clip boundaries: {boundaries}")
    else:
        video_path = args.video[0]

    clip_name = os.path.splitext(os.path.basename(video_path))[0]

    # ---- Step 1: Footage Analyzer ----
    banner(1, "Analyzing footage (metadata + silence gaps)")
    analyze_footage(video_path)
    analysis_path = os.path.join(ANALYSIS_DIR, f"{clip_name}_analysis.json")

    # ---- Step 1.5: Reference Video Matching (only runs if --reference given) ----
    auto_pacing_commands_path = None
    if args.reference:
        banner("1.5", "Analyzing reference video's cut rhythm")
        reference_profile = analyze_reference_video(args.reference)
        ref_name = os.path.splitext(os.path.basename(args.reference))[0]
        reference_profile_path = os.path.join(REFERENCE_ANALYSIS_DIR, f"{ref_name}_reference_profile.json")

        print("Generating auto-pacing beats to match reference rhythm...")
        generate_pacing_commands(reference_profile_path, analysis_path)
        auto_pacing_commands_path = os.path.join(SPECS_DIR, "auto_pacing_commands.json")

    # ---- Step 2: Prompt Enhancer ----
    banner(2, "Translating prompt into structured commands")
    prompt_text = load_prompt_text(args)
    enhance_prompt(prompt_text)
    enhanced_prompt_path = os.path.join(ENHANCER_SPECS_DIR, "enhanced_prompt.json")

    # ---- Step 3: Creative Planner ----
    banner(3, "Merging commands with real silence data" + (" + reference pacing" if auto_pacing_commands_path else ""))
    plan = build_creative_plan(enhanced_prompt_path, analysis_path, auto_pacing_commands_path)
    log_unmapped_requests(plan.get("unmapped_instructions", []), source_video=video_path)
    creative_plan_path = os.path.join(SPECS_DIR, "creative_plan.json")

    # ---- Step 4: Timeline Spec Builder ----
    banner(4, "Building final timeline spec (segments + remapped timestamps + captions)")
    build_timeline_spec(creative_plan_path, captions_file_path=args.captions)
    timeline_spec_path = os.path.join(SPECS_DIR, "timeline_spec.json")

    if args.skip_render:
        print(f"\n--skip-render set. Stopping here.")
        print(f"Review the plan at: {timeline_spec_path}")
        return

    # ---- Step 5: Executor ----
    from executor.executor import build_video

    banner(5, "Rendering final video")
    output_path = build_video(timeline_spec_path, output_path=args.output)

    # ---- Step 6: Quality Checks ----
    from qc.quality_checks import run_quality_checks

    banner(6, "Running quality checks on the rendered output")
    qc_report = run_quality_checks(timeline_spec_path, output_path, analysis_path)

    print(f"\n{'=' * 60}")
    print(f"PIPELINE COMPLETE. Final video: {output_path}")
    print(f"QC status: {qc_report['overall_status']}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    args = parse_args()
    try:
        run_pipeline(args)
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}", file=sys.stderr)
        sys.exit(1)