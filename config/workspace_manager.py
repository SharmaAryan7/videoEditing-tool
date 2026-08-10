"""
workspace_manager.py

PURPOSE:
Since we're not using a database yet, this is our temporary approach to
keeping the data/ folder clean: rather than keeping history, we WIPE
intermediate files from the previous job before starting a new one.

This is called automatically at the start of a new pipeline run (via
main.py), and can also be triggered manually — this is exactly what the
"Reset Project" button in the UI spec should call.

WHAT GETS CLEARED (by default):
    data/analysis/          (footage analysis JSONs + temp audio files)
    data/specs/              (enhanced_prompt.json, creative_plan.json, timeline_spec.json)
    data/output/              (rendered videos)
    data/qc_reports/          (QC report JSONs)

WHAT NEVER GETS CLEARED (unless explicitly asked via clear_raw=True):
    data/raw/                 (your uploaded source footage + caption files —
                               these are the one thing you'd actually be upset
                               to lose accidentally)
    data/assets/               (shared music/sound-effect library — reused
                               across jobs, not job-specific)

This is intentionally simple and destructive by design — there is no undo,
no archive, no "are you sure" built into the function itself (that
confirmation belongs in the UI layer, e.g. a confirm dialog before calling
this from a Streamlit "Reset Project" button).
"""

import os
import shutil

# Folders that get wiped on every cleanup call
INTERMEDIATE_DIRS = [
    os.path.join("data", "analysis"),
    os.path.join("data", "specs"),
    os.path.join("data", "output"),
    os.path.join("data", "qc_reports"),
    os.path.join("data", "sequenced"),  # combined multi-clip videos — generated, not raw uploads
    os.path.join("data", "reference_analysis"),  # reference video style profiles — generated, not raw
]

# Folders that are NEVER touched unless explicitly requested
PROTECTED_DIRS = [
    os.path.join("data", "raw"),
    os.path.join("data", "assets"),
]


def _clear_directory_contents(dir_path):
    """Deletes everything INSIDE a directory, but keeps the directory itself
    (so the folder structure stays intact for the next run)."""
    if not os.path.exists(dir_path):
        return 0

    cleared_count = 0
    for entry in os.listdir(dir_path):
        entry_path = os.path.join(dir_path, entry)
        try:
            if os.path.isfile(entry_path) or os.path.islink(entry_path):
                os.remove(entry_path)
                cleared_count += 1
            elif os.path.isdir(entry_path):
                shutil.rmtree(entry_path)
                cleared_count += 1
        except Exception as e:
            print(f"⚠️  Could not remove {entry_path}: {e}")

    return cleared_count


def clear_workspace(clear_raw=False, verbose=True):
    """
    Main entry point. Clears all intermediate pipeline files, keeping the
    folder structure itself intact.

    clear_raw: if True, ALSO deletes uploaded source footage/captions in
        data/raw/. Defaults to False — raw uploads should only be cleared
        when the user explicitly wants a completely fresh project, e.g. via
        a distinctly-labeled "Clear Everything" action, not a routine reset.
    """
    dirs_to_clear = list(INTERMEDIATE_DIRS)
    if clear_raw:
        dirs_to_clear.append(os.path.join("data", "raw"))

    total_cleared = 0
    for dir_path in dirs_to_clear:
        count = _clear_directory_contents(dir_path)
        total_cleared += count
        if verbose and count > 0:
            print(f"Cleared {count} item(s) from {dir_path}")
        # Recreate the directory in case it was removed as a subfolder somewhere
        os.makedirs(dir_path, exist_ok=True)

    if verbose:
        scope = "raw uploads + intermediate files" if clear_raw else "intermediate files only"
        print(f"\n✅ Workspace reset ({scope}). {total_cleared} item(s) removed.")

    return total_cleared


if __name__ == "__main__":
    # Standalone test — run this directly to manually reset the workspace
    import sys

    clear_raw_flag = "--clear-raw" in sys.argv
    if clear_raw_flag:
        confirm = input(
            "⚠️  This will ALSO delete your uploaded raw footage and captions "
            "in data/raw/. Type 'yes' to confirm: "
        )
        if confirm.strip().lower() != "yes":
            print("Cancelled — nothing was deleted.")
            sys.exit(0)

    clear_workspace(clear_raw=clear_raw_flag)