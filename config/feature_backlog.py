"""
feature_backlog.py

PURPOSE:
Persistent, developer-only log of "unmapped instructions" — things users
asked for that prompt_enhancer.py couldn't map to any currently supported
action. This is NOT cleared by workspace_manager's cleanup (unlike almost
everything else in data/, this is meant to accumulate across sessions) and
is NOT shown anywhere in the normal user-facing UI. It's a backlog for the
developer to review later and decide what to actually build next, based on
real recurring requests instead of guessing.

ACCESS:
Gated behind a simple secret code (DEV_ACCESS_CODE in .env) in the
Streamlit UI's hidden Developer tab. This is NOT real authentication — a
solo prototype's version of "not visible to a normal editor using the
tool," not a genuine security boundary. Don't rely on this to protect
anything sensitive.

NO DEDUPING ON PURPOSE:
If the same kind of request comes up repeatedly across different sessions,
that repetition is a useful signal (real demand), not noise worth
collapsing away.
"""

import os
import json
from datetime import datetime, timezone

BACKLOG_DIR = os.path.join("data", "dev_backlog")
BACKLOG_FILE = os.path.join(BACKLOG_DIR, "unmapped_requests.json")


def _load_backlog():
    if not os.path.exists(BACKLOG_FILE):
        return []
    with open(BACKLOG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_backlog(entries):
    os.makedirs(BACKLOG_DIR, exist_ok=True)
    with open(BACKLOG_FILE, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


def log_unmapped_requests(unmapped_instructions, source_video=None):
    """
    Appends each unmapped instruction to the persistent backlog, tagged
    with when it happened and (optionally) which video/job it came from.
    """
    if not unmapped_instructions:
        return

    entries = _load_backlog()
    timestamp = datetime.now(timezone.utc).isoformat()

    for instruction in unmapped_instructions:
        entries.append({
            "instruction": instruction,
            "logged_at": timestamp,
            "source_video": source_video,
        })

    _save_backlog(entries)


def get_backlog():
    """Returns the full backlog, most recent entries first."""
    entries = _load_backlog()
    return list(reversed(entries))


def clear_backlog():
    """Manually wipes the backlog. Developer action only — never called automatically."""
    _save_backlog([])