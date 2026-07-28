"""
app.py

PURPOSE:
A real (not mocked) Streamlit UI wrapping the actual pipeline — this calls
the exact same functions main.py does, directly in Python, since Streamlit
IS Python. No separate backend/API layer needed.

WORKFLOW:
    1. Upload a video (and optionally a .srt captions file)
    2. Write a detailed prompt
    3. Click "Run Pipeline" — runs all 6 stages, shown step-by-step
    4. Preview the rendered video directly in the browser (this is where
       you check caption sync — just watch it right here)
    5. Review the QC report
    6. "Reset Project" clears intermediate files for a clean next run

KNOWN LIMITATION (flagged, not hidden):
Streamlit runs single-threaded and reruns top-to-bottom on interaction.
The pipeline runs SYNCHRONOUSLY inside the "Run Pipeline" button's click
handler — meaning the UI will appear to freeze/spin while processing.
For a solo prototype this is an acceptable tradeoff (matches our "temporary
approach" philosophy); real background-job handling is a later concern,
not solved here.

REQUIREMENTS:
    pip install streamlit
    Run with: streamlit run control_panel/app.py
    (Run from the project ROOT, not from inside control_panel/, so that
    brain/, executor/, qc/, config/ are all importable.)
"""

import os
import sys
import streamlit as st

# Make sure the project root is importable regardless of how Streamlit
# was launched (streamlit run sometimes changes the working assumptions
# around sys.path compared to a plain `python` invocation).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.workspace_manager import clear_workspace
from brain.footage_analyzer import analyze_footage, ANALYSIS_DIR
from brain.prompt_enhancer import enhance_prompt, SPECS_DIR as ENHANCER_SPECS_DIR
from brain.creative_planner import build_creative_plan
from brain.timeline_spec_builder import build_timeline_spec

SPECS_DIR = os.path.join("data", "specs")
RAW_DIR = os.path.join("data", "raw")
OUTPUT_DIR = os.path.join("data", "output")

st.set_page_config(page_title="AI Video Editor", page_icon="", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save_uploaded_file(uploaded_file, target_dir):
    """Saves a Streamlit UploadedFile to disk and returns its path."""
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


def run_full_pipeline(video_path, prompt_text, captions_path, status_box):
    """
    Runs all 6 pipeline stages in order, updating the given st.status box
    as it goes. Mirrors main.py's run_pipeline exactly — same functions,
    same order — just with Streamlit-friendly progress output instead of
    print() banners.
    """
    clip_name = os.path.splitext(os.path.basename(video_path))[0]

    status_box.write("**Step 1/6** — Analyzing footage (metadata + silence gaps)...")
    analyze_footage(video_path)
    analysis_path = os.path.join(ANALYSIS_DIR, f"{clip_name}_analysis.json")

    status_box.write("**Step 2/6** — Translating prompt into structured commands (Gemini)...")
    enhance_prompt(prompt_text)
    enhanced_prompt_path = os.path.join(ENHANCER_SPECS_DIR, "enhanced_prompt.json")

    status_box.write("**Step 3/6** — Merging commands with real silence data...")
    build_creative_plan(enhanced_prompt_path, analysis_path)
    creative_plan_path = os.path.join(SPECS_DIR, "creative_plan.json")

    status_box.write("**Step 4/6** — Building final timeline spec (segments, timestamps, captions)...")
    build_timeline_spec(creative_plan_path, captions_file_path=captions_path)
    timeline_spec_path = os.path.join(SPECS_DIR, "timeline_spec.json")

    status_box.write("**Step 5/6** — Rendering final video (this is the slow part)...")
    from executor.executor import build_video
    output_path = build_video(timeline_spec_path)

    status_box.write("**Step 6/6** — Running quality checks...")
    from qc.quality_checks import run_quality_checks
    qc_report = run_quality_checks(timeline_spec_path, output_path, analysis_path)

    return output_path, qc_report, timeline_spec_path


def render_qc_report(qc_report):
    status_colors = {"PASS": "🟢", "WARN": "🟡", "FAIL": "🔴"}
    overall = qc_report["overall_status"]
    st.subheader(f"{status_colors.get(overall, '⚪')} QC Status: {overall}")

    for name, result in qc_report["checks"].items():
        icon = status_colors.get(result["status"], "⚪")
        with st.expander(f"{icon} {name.replace('_', ' ').title()} — {result['status']}"):
            st.write(result["detail"])
            if "items" in result:
                for item in result["items"]:
                    st.write(f"- {item}")


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
if "output_path" not in st.session_state:
    st.session_state.output_path = None
if "qc_report" not in st.session_state:
    st.session_state.qc_report = None
if "timeline_spec_path" not in st.session_state:
    st.session_state.timeline_spec_path = None


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title(" AI Video Editor")
st.caption("Upload footage, describe the edit, get a rendered draft back.")

col_reset = st.columns([5, 1])[1]
with col_reset:
    if st.button("🗑️ Reset Project", use_container_width=True):
        cleared = clear_workspace(clear_raw=False)
        st.session_state.output_path = None
        st.session_state.qc_report = None
        st.session_state.timeline_spec_path = None
        st.success(f"Workspace reset. {cleared} item(s) removed.")

st.divider()

left, right = st.columns([1, 1])

with left:
    st.subheader("1. Upload")
    video_file = st.file_uploader("Raw video", type=["mp4", "mov", "mkv"])
    captions_file = st.file_uploader("Captions (.srt) — optional", type=["srt"])

    st.subheader("2. Describe the edit")
    prompt_text = st.text_area(
        "Be as detailed as you like — timestamps, effects, tone, target length...",
        height=160,
        placeholder="At around 2 seconds add a quick zoom in, remove any awkward silences, keep it energetic, under 45 seconds total.",
    )

    api_key_missing = not os.getenv("GEMINI_API_KEY")
    if api_key_missing:
        st.warning("GEMINI_API_KEY not found in your .env file — the pipeline will fail at Step 2 until this is set.")

    run_clicked = st.button(
        "▶️ Run Pipeline",
        type="primary",
        disabled=(video_file is None or not prompt_text.strip()),
        use_container_width=True,
    )

with right:
    st.subheader("Result")

    if run_clicked:
        video_path = save_uploaded_file(video_file, RAW_DIR)
        captions_path = save_uploaded_file(captions_file, RAW_DIR) if captions_file else None

        status_box = st.status("Running pipeline...", expanded=True)
        try:
            output_path, qc_report, timeline_spec_path = run_full_pipeline(
                video_path, prompt_text, captions_path, status_box
            )
            status_box.update(label="Pipeline complete ✅", state="complete", expanded=False)

            st.session_state.output_path = output_path
            st.session_state.qc_report = qc_report
            st.session_state.timeline_spec_path = timeline_spec_path

        except Exception as e:
            status_box.update(label="Pipeline failed ❌", state="error", expanded=True)
            st.error(f"Pipeline failed: {e}")
            with st.expander("Full error details"):
                st.exception(e)

    if st.session_state.output_path and os.path.exists(st.session_state.output_path):
        st.video(st.session_state.output_path)
        st.caption("Watch above to check caption sync and effect timing before downloading.")

        with open(st.session_state.output_path, "rb") as f:
            st.download_button(
                "⬇️ Download final video",
                data=f.read(),
                file_name=os.path.basename(st.session_state.output_path),
                mime="video/mp4",
                use_container_width=True,
            )

        if st.session_state.qc_report:
            st.divider()
            render_qc_report(st.session_state.qc_report)
    else:
        st.info("Upload a video, write a prompt, and click Run Pipeline to see results here.")