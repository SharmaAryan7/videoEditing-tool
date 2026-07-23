"""
main.py

PURPOSE:
Orchestrates the full pipeline end-to-end so you don't have to manually run
each brain/ script and hand-edit paths between steps:

    1. footage_analyzer   -> data/analysis/<clip>_analysis.json
    2. prompt_enhancer    -> data/specs/enhanced_prompt.json
    3. creative_planner   -> data/specs/creative_plan.json
    4. timeline_spec_builder -> data/specs/timeline_spec.json
    5. executor           -> data/output/<clip>_final.mp4

Each stage's output file is exactly what the next stage expects as input —
this script just calls them in order and passes the right paths along,
matching each module's existing function signature. No stage's logic was
changed to build this.

USAGE:
    python main.py --video data/raw/clip3.mp4 --prompt "at 2 seconds add a quick zoom in..."
    python main.py --video data/raw/clip3.mp4 --prompt-file my_prompt.txt
    python main.py --video data/raw/clip3.mp4 --prompt "..." --skip-render

FLAGS:
    --video PATH        Required. Path to the raw source clip.
    --prompt TEXT        The casual editing instructions, as a string.
    --prompt-file PATH    Same as --prompt, but read from a text file
                          (use this for long/multi-line prompts).
    --skip-render         Run stages 1-4 only and stop before executor.py.
                          Useful for reviewing timeline_spec.json before
                          committing to a render.
    --output PATH         Optional. Custom path for the final rendered video
                          (default: data/output/<clip>_final.mp4).

Exactly one of --prompt / --prompt-file is required unless --skip-render
is combined with re-running only earlier stages is desired — this script
still always requires a prompt today, since creative_planner needs
enhanced_prompt.json to exist.

NOTE: prompt_enhancer.py needs a GEMINI_API_KEY in a .env file at the repo
root. If it's missing, this script will stop with a clear error before
wasting time on later stages.
"""

import os
import sys
import argparse

from brain.footage_analyzer import analyze_footage, ANALYSIS_DIR
from brain.prompt_enhancer import enhance_prompt, SPECS_DIR as ENHANCER_SPECS_DIR
from brain.creative_planner import build_creative_plan
from brain.timeline_spec_builder import build_timeline_spec

SPECS_DIR = os.path.join("data", "specs")


def parse_args():
    parser = argparse.ArgumentParser(description="Run the full video-editing pipeline end-to-end.")
    parser.add_argument("--video", required=True, help="Path to the raw source clip, e.g. data/raw/clip3.mp4")
    parser.add_argument("--prompt", help="Casual editing instructions as a plain string.")
    parser.add_argument("--prompt-file", help="Path to a text file containing the editing instructions.")
    parser.add_argument("--skip-render", action="store_true",
                         help="Stop after building timeline_spec.json; don't run the executor.")
    parser.add_argument("--output", help="Custom output path for the final rendered video.")
    args = parser.parse_args()

    if not args.prompt and not args.prompt_file:
        parser.error("You must provide either --prompt or --prompt-file.")
    if args.prompt and args.prompt_file:
        parser.error("Provide only one of --prompt or --prompt-file, not both.")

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
    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Video file not found: {args.video}")

    clip_name = os.path.splitext(os.path.basename(args.video))[0]

    # ---- Step 1: Footage Analyzer ----
    banner(1, "Analyzing footage (metadata + silence gaps)")
    analyze_footage(args.video)
    analysis_path = os.path.join(ANALYSIS_DIR, f"{clip_name}_analysis.json")

    # ---- Step 2: Prompt Enhancer ----
    banner(2, "Translating prompt into structured commands")
    prompt_text = load_prompt_text(args)
    enhance_prompt(prompt_text)
    enhanced_prompt_path = os.path.join(ENHANCER_SPECS_DIR, "enhanced_prompt.json")

    # ---- Step 3: Creative Planner ----
    banner(3, "Merging commands with real silence data")
    build_creative_plan(enhanced_prompt_path, analysis_path)
    creative_plan_path = os.path.join(SPECS_DIR, "creative_plan.json")

    # ---- Step 4: Timeline Spec Builder ----
    banner(4, "Building final timeline spec (segments + remapped timestamps)")
    build_timeline_spec(creative_plan_path)
    timeline_spec_path = os.path.join(SPECS_DIR, "timeline_spec.json")

    if args.skip_render:
        print(f"\n--skip-render set. Stopping here.")
        print(f"Review the plan at: {timeline_spec_path}")
        return

    # ---- Step 5: Executor ----
    # Imported here, not at module top, so --skip-render runs don't require
    # moviepy's heavier render-path dependencies to even be importable.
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