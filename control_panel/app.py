"""
app.py

PURPOSE:
A real (not mocked) Streamlit UI wrapping the actual pipeline — this calls
the exact same functions main.py does, directly in Python, since Streamlit
IS Python. No separate backend/API layer needed.

TWO-STEP WORKFLOW (matches how a real editor actually works: get an
accurate transcript FIRST, fix any errors, THEN cut):

    TAB 1 — Generate Captions
        Upload a single raw video. The tool transcribes it with Whisper,
        generates a properly-timed .srt, and shows it to you as EDITABLE
        text right in the browser — fix any misspellings or timing issues
        yourself, then download the corrected file.

    TAB 2 — Edit Video
        Upload your video(s) + prompt, and optionally the caption file you
        just reviewed/corrected in Tab 1 (or any .srt you already have).
        Runs the full pipeline and shows you the rendered result.

These are deliberately DECOUPLED, not automatically bridged — you download
from Tab 1 and re-upload in Tab 2, exactly matching how you described this
workflow. No hidden session-state magic linking them.

KNOWN LIMITATION (flagged, not hidden):
Caption generation (Tab 1) only supports a SINGLE video, not multiple
clips — generating captions correctly for multiple clips needs to happen
AFTER clip sequencing (so timestamps land on the combined timeline), and
Tab 1 runs standalone before any sequencing happens. Multi-clip + auto-
captions together isn't wired yet.

Streamlit also runs single-threaded and reruns top-to-bottom on
interaction — both the caption generation and the full pipeline run
SYNCHRONOUSLY inside their button click handlers, so the UI will appear to
freeze/spin while processing. Acceptable for a solo prototype; real
background-job handling is a later concern.

REQUIREMENTS:
    pip install streamlit
    Run with: streamlit run control_panel/app.py
    (Run from the project ROOT, not from inside control_panel/.)
"""

import os
import sys
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.workspace_manager import clear_workspace
from executor.clip_sequencer import sequence_clips
from brain.footage_analyzer import analyze_footage, ANALYSIS_DIR
from brain.prompt_enhancer import enhance_prompt, SPECS_DIR as ENHANCER_SPECS_DIR
from brain.creative_planner import build_creative_plan
from brain.timeline_spec_builder import build_timeline_spec
from brain.reference_analyzer import analyze_reference_video, REFERENCE_ANALYSIS_DIR
from brain.style_matcher import generate_pacing_commands
from brain.caption_generator import generate_captions_from_audio, _seconds_to_srt_timestamp
from caption_color_editor import caption_color_editor
from config.feature_backlog import log_unmapped_requests, get_backlog, clear_backlog

SPECS_DIR = os.path.join("data", "specs")
RAW_DIR = os.path.join("data", "raw")
OUTPUT_DIR = os.path.join("data", "output")

st.set_page_config(page_title="AI Video Editor", page_icon="🎬", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save_uploaded_file(uploaded_file, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    path = os.path.join(target_dir, uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


def run_full_pipeline(video_paths, prompt_text, captions_path, reference_path, status_box):
    if len(video_paths) > 1:
        status_box.write(f"**Step 0.5/7** — Sequencing {len(video_paths)} clips in order...")
        video_path, boundaries = sequence_clips(video_paths, job_name="job")
        with status_box:
            st.caption(f"Combined {len(video_paths)} clips into one {round(boundaries[-1]['end'], 1)}s timeline.")
    else:
        video_path = video_paths[0]

    clip_name = os.path.splitext(os.path.basename(video_path))[0]

    status_box.write("**Step 1/7** — Analyzing footage (metadata + silence gaps)...")
    analyze_footage(video_path)
    analysis_path = os.path.join(ANALYSIS_DIR, f"{clip_name}_analysis.json")

    auto_pacing_commands_path = None
    if reference_path:
        status_box.write("**Step 1.5/7** — Analyzing reference video's cut rhythm...")
        reference_profile = analyze_reference_video(reference_path)
        ref_name = os.path.splitext(os.path.basename(reference_path))[0]
        reference_profile_path = os.path.join(REFERENCE_ANALYSIS_DIR, f"{ref_name}_reference_profile.json")
        generate_pacing_commands(reference_profile_path, analysis_path)
        auto_pacing_commands_path = os.path.join(SPECS_DIR, "auto_pacing_commands.json")
        with status_box:
            st.caption(
                f"Reference: {reference_profile['num_shots']} shots, "
                f"{reference_profile['cuts_per_minute']} cuts/min — beats generated to match."
            )

    status_box.write("**Step 2/7** — Translating prompt into structured commands (Gemini)...")
    enhance_prompt(prompt_text)
    enhanced_prompt_path = os.path.join(ENHANCER_SPECS_DIR, "enhanced_prompt.json")

    status_box.write("**Step 3/7** — Merging commands with real silence data...")
    plan = build_creative_plan(enhanced_prompt_path, analysis_path, auto_pacing_commands_path)
    log_unmapped_requests(plan.get("unmapped_instructions", []), source_video=video_path)
    creative_plan_path = os.path.join(SPECS_DIR, "creative_plan.json")

    status_box.write("**Step 4/7** — Building final timeline spec (segments, timestamps, captions)...")
    build_timeline_spec(creative_plan_path, captions_file_path=captions_path)
    timeline_spec_path = os.path.join(SPECS_DIR, "timeline_spec.json")

    status_box.write("**Step 5/7** — Rendering final video (this is the slow part)...")
    from executor.executor import build_video
    output_path = build_video(timeline_spec_path)

    status_box.write("**Step 6/7** — Running quality checks...")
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


def captions_list_to_srt_text(captions):
    lines = []
    for i, cap in enumerate(captions, start=1):
        text = cap["text"]
        if cap.get("color"):
            text = f"<color:{cap['color']}>{text}</color>"
        lines.append(str(i))
        lines.append(f"{_seconds_to_srt_timestamp(cap['start'])} --> {_seconds_to_srt_timestamp(cap['end'])}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
for key, default in [
    ("output_path", None), ("qc_report", None), ("timeline_spec_path", None),
    ("generated_srt_text", None), ("generated_srt_source_video", None),
    ("generated_captions_raw", None), ("generated_caption_mode", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("🎬 AI Video Editor")

col_reset = st.columns([5, 1])[1]
with col_reset:
    if st.button("🗑️ Reset Project", use_container_width=True):
        cleared = clear_workspace(clear_raw=False)
        for key in ["output_path", "qc_report", "timeline_spec_path", "generated_srt_text",
                    "generated_srt_source_video", "generated_captions_raw", "generated_caption_mode"]:
            st.session_state[key] = None
        st.success(f"Workspace reset. {cleared} item(s) removed.")

st.divider()

tab1, tab2, tab3 = st.tabs(["📝 Step 1 — Generate Captions", "🎬 Step 2 — Edit Video", "🔒 Developer"])

# ---------------------------------------------------------------------------
# TAB 1: Generate Captions
# ---------------------------------------------------------------------------
with tab1:
    st.caption(
        "Upload a video to auto-generate word-synced captions. Review the result below, "
        "fix any errors directly in the text, then download the corrected file to use in Step 2."
    )
    st.caption("⚠️ Single video only — not yet wired for multi-clip sequences.")

    caption_video_file = st.file_uploader("Video to caption", type=["mp4", "mov", "mkv"], key="caption_video")

    caption_style = st.radio(
        "Caption style",
        options=["Grouped (3-5 words per line)", "Word-by-word"],
        horizontal=True,
    )
    caption_mode = "word_by_word" if caption_style == "Word-by-word" else "grouped"

    if st.button("🪄 Generate Captions", disabled=(caption_video_file is None)):
        video_path = save_uploaded_file(caption_video_file, RAW_DIR)
        with st.spinner("Transcribing audio and generating captions..."):
            try:
                captions = generate_captions_from_audio(video_path, caption_mode=caption_mode)
                st.session_state.generated_captions_raw = captions
                st.session_state.generated_srt_text = captions_list_to_srt_text(captions)
                st.session_state.generated_srt_source_video = caption_video_file.name
                st.session_state.generated_caption_mode = caption_mode
                st.success(f"Generated {len(captions)} caption line(s) from {caption_video_file.name}.")
            except Exception as e:
                st.error(f"Caption generation failed: {e}")
                with st.expander("Full error details"):
                    st.exception(e)

    if st.session_state.get("generated_captions_raw") and st.session_state.get("generated_caption_mode") == "word_by_word":
        st.write("**Highlight words** — click and drag across a phrase, then click a color to apply it.")
        raw_captions = st.session_state.generated_captions_raw
        words_input = [{"text": c["text"], "start": c["start"], "end": c["end"]} for c in raw_captions]

        editor_result = caption_color_editor(words_input, key="caption_color_editor_widget")

        if editor_result:
            colored_captions = [
                {"start": w["start"], "end": w["end"], "text": w["text"], "color": w["color"]}
                for w in editor_result
            ]
            st.session_state.generated_srt_text = captions_list_to_srt_text(colored_captions)

    if st.session_state.generated_srt_text:
        st.write(f"**Editing captions for:** {st.session_state.generated_srt_source_video}")
        edited_srt = st.text_area(
            "Review and correct the generated captions (standard .srt format)",
            value=st.session_state.generated_srt_text,
            height=350,
        )
        st.download_button(
            "⬇️ Download corrected captions (.srt)",
            data=edited_srt,
            file_name=f"{os.path.splitext(st.session_state.generated_srt_source_video)[0]}_captions.srt",
            mime="text/plain",
        )
        st.caption("Upload this file in Step 2 to use it for the final edit.")

# ---------------------------------------------------------------------------
# TAB 2: Edit Video
# ---------------------------------------------------------------------------
with tab2:
    left, right = st.columns([1, 1])

    with left:
        st.subheader("1. Upload")
        video_files = st.file_uploader(
            "Raw video(s) — if uploading multiple, they'll be joined in the order shown below",
            type=["mp4", "mov", "mkv"],
            accept_multiple_files=True,
            key="edit_videos",
        )
        if video_files and len(video_files) > 1:
            st.caption("Sequence order: " + " → ".join(f.name for f in video_files))
            st.caption("⚠️ Order isn't reorderable yet — remove and re-upload in the order you want if needed.")

        captions_file = st.file_uploader(
            "Captions (.srt) — optional. Use the file you downloaded from Step 1, or your own.",
            type=["srt"],
            key="edit_captions",
        )

        reference_file = st.file_uploader(
            "Reference video — optional. If given, its cut rhythm is analyzed and matched "
            "with auto-generated zoom beats. Skip this if you just want to do a couple of "
            "quick edits without style-matching.",
            type=["mp4", "mov", "mkv"],
            key="edit_reference",
        )

        st.subheader("2. Describe the edit")

        captions_only_mode = st.checkbox(
            "🔒 Captions only — don't cut, zoom, or apply any effects (keeps the video exactly as-is)"
        )

        BASELINE_PROMPT = (
            "Keep the entire video exactly as it is. Do not remove any silence. "
            "Do not add any zoom, fade, speed changes, or other effects."
        )

        prompt_text = st.text_area(
            "Be as detailed as you like — timestamps, effects, tone, target length...",
            value=BASELINE_PROMPT if captions_only_mode else "",
            height=160,
            placeholder="At around 2 seconds add a quick zoom in, remove any awkward silences, keep it energetic, under 45 seconds total.",
            disabled=captions_only_mode,
            key="edit_prompt",
        )

        api_key_missing = not os.getenv("GEMINI_API_KEY")
        if api_key_missing:
            st.warning("GEMINI_API_KEY not found in your .env file — the pipeline will fail at Step 2 until this is set.")

        run_clicked = st.button(
            "▶️ Run Pipeline",
            type="primary",
            disabled=(not video_files or not prompt_text.strip()),
            use_container_width=True,
        )

    with right:
        st.subheader("Result")

        if run_clicked:
            video_paths = [save_uploaded_file(f, RAW_DIR) for f in video_files]
            captions_path = save_uploaded_file(captions_file, RAW_DIR) if captions_file else None
            reference_path = save_uploaded_file(reference_file, RAW_DIR) if reference_file else None

            status_box = st.status("Running pipeline...", expanded=True)
            try:
                output_path, qc_report, timeline_spec_path = run_full_pipeline(
                    video_paths, prompt_text, captions_path, reference_path, status_box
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

# ---------------------------------------------------------------------------
# TAB 3: Developer (hidden backlog of unmapped requests — not real auth,
# just not visible to a normal editor using the tool without the code)
# ---------------------------------------------------------------------------
with tab3:
    dev_code_required = os.getenv("DEV_ACCESS_CODE")

    if not dev_code_required:
        st.warning(
            "DEV_ACCESS_CODE not set in your .env file — the Developer tab is locked "
            "until you set one. Add DEV_ACCESS_CODE=yourcode to .env, then restart."
        )
    else:
        entered_code = st.text_input("Developer access code", type="password", key="dev_access_code")
        if entered_code == dev_code_required:
            st.success("Access granted.")
            st.subheader("Unmapped Request Backlog")
            st.caption(
                "Instructions users asked for that the tool couldn't map to any supported "
                "action yet. This persists across sessions and is never shown to normal users — "
                "use it to see real, recurring requests before deciding what to build next."
            )

            backlog = get_backlog()
            if not backlog:
                st.info("Nothing logged yet.")
            else:
                st.write(f"**{len(backlog)} logged request(s)**")
                for entry in backlog:
                    with st.expander(f"\"{entry['instruction'][:60]}\" — {entry['logged_at']}"):
                        st.write(f"**Full instruction:** {entry['instruction']}")
                        st.write(f"**Logged at:** {entry['logged_at']}")
                        st.write(f"**Source video:** {entry.get('source_video', 'unknown')}")

                st.divider()
                if st.button("🗑️ Clear backlog"):
                    clear_backlog()
                    st.success("Backlog cleared.")
                    st.rerun()
        elif entered_code:
            st.error("Incorrect code.")