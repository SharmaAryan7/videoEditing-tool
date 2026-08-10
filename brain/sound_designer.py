"""
sound_designer.py

PURPOSE:
The first real "Sound Design" piece from the master prompt — specifically
the "Zoom -> Whoosh" pairing. Every auto-generated zoom beat (from
style_matcher.py) gets a matching whoosh sound effect at the same
timestamp, using the EXISTING add_audio action (already implemented and
tested in executor.py) — no new executor logic needed, just new commands
in the format it already understands.

WHY A SYNTHESIZED SOUND, NOT A REAL SFX FILE:
Sourcing licensed sound effect packs is a real legal/licensing complication
we're deliberately avoiding for now. Instead, this generates a simple
placeholder whoosh using basic audio synthesis (a descending frequency
sweep with a fade envelope) — no external assets, no licensing questions,
fully self-contained. It won't sound "premium" — that's an honest
limitation, not hidden — but it proves the Zoom -> Whoosh wiring works
end-to-end before investing in better sound assets later.

SCOPE (v1, deliberately narrow):
Only the Zoom -> Whoosh pairing is built. The master prompt's other 7
sound-design pairings (Text->Pop, Transition->Swipe, Graph->Digital swoosh,
Notification->sound, Important point->Bass hit, Reveal->Riser,
Ending->Boom impact) are NOT built yet — each needs either a real trigger
event we don't generate yet (e.g. "important point" requires semantic
understanding of the transcript) or a separate synthesized sound. Deferred
on purpose, not forgotten.

Expected usage:
    Called from style_matcher.py — for each auto-generated zoom command,
    a paired add_audio command is appended pointing at the synthesized
    whoosh file.
"""

import os
import numpy as np
from pydub import AudioSegment

AUDIO_ASSETS_DIR = os.path.join("data", "assets", "audio")
WHOOSH_FILENAME = "whoosh_synthesized.wav"
WHOOSH_PATH = os.path.join(AUDIO_ASSETS_DIR, WHOOSH_FILENAME)
POP_FILENAME = "pop_synthesized.wav"
POP_PATH = os.path.join(AUDIO_ASSETS_DIR, POP_FILENAME)
IMPACT_FILENAME = "impact_synthesized.wav"
IMPACT_PATH = os.path.join(AUDIO_ASSETS_DIR, IMPACT_FILENAME)

WHOOSH_DURATION_SECONDS = 0.4
SAMPLE_RATE = 44100


def _synthesize_whoosh(duration=WHOOSH_DURATION_SECONDS, sample_rate=SAMPLE_RATE):
    """
    Generates a simple whoosh sound: a descending frequency sweep
    (800Hz -> 150Hz) with an amplitude envelope that fades in quickly and
    out smoothly, plus a little filtered noise for texture. Basic
    synthesis, not a real recorded sound effect — an honest placeholder.
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    # Descending frequency sweep (the core "whoosh" pitch drop)
    start_freq, end_freq = 800, 150
    freq_sweep = start_freq + (end_freq - start_freq) * (t / duration)
    tone = np.sin(2 * np.pi * freq_sweep * t)

    # A little noise texture, mixed in lightly, for a more "air" like character
    noise = np.random.normal(0, 0.3, len(t))

    signal = 0.7 * tone + 0.3 * noise

    # Amplitude envelope: quick fade in, smooth fade out
    envelope = np.ones_like(t)
    fade_in_samples = int(0.02 * sample_rate)
    fade_out_samples = int(0.3 * sample_rate)
    envelope[:fade_in_samples] = np.linspace(0, 1, fade_in_samples)
    envelope[-fade_out_samples:] = np.linspace(1, 0, fade_out_samples)

    signal = signal * envelope

    # Normalize to 16-bit PCM range
    signal = signal / np.max(np.abs(signal))
    signal_int16 = (signal * 32767 * 0.8).astype(np.int16)  # 0.8 headroom, avoid clipping

    audio_segment = AudioSegment(
        signal_int16.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,  # 16-bit
        channels=1,
    )
    return audio_segment


def ensure_whoosh_asset_exists():
    """
    Generates the whoosh SFX file once, if it doesn't already exist.
    Saved to data/assets/audio/, which is a PROTECTED, persistent folder —
    never wiped by workspace_manager's cleanup — so this only needs to be
    synthesized once, not regenerated on every run.
    """
    if os.path.exists(WHOOSH_PATH):
        return WHOOSH_PATH

    os.makedirs(AUDIO_ASSETS_DIR, exist_ok=True)
    print("Synthesizing placeholder whoosh SFX (one-time)...")
    whoosh = _synthesize_whoosh()
    whoosh.export(WHOOSH_PATH, format="wav")
    print(f"✅ Whoosh SFX saved to {WHOOSH_PATH}")
    return WHOOSH_PATH


def _synthesize_pop(duration=0.1, sample_rate=SAMPLE_RATE):
    """Short, high-pitched blip with a fast decay — for text/caption pops."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    tone = np.sin(2 * np.pi * 1200 * t)
    envelope = np.exp(-t * 40)  # fast exponential decay
    signal = tone * envelope
    signal = signal / np.max(np.abs(signal))
    signal_int16 = (signal * 32767 * 0.8).astype(np.int16)
    return AudioSegment(signal_int16.tobytes(), frame_rate=sample_rate, sample_width=2, channels=1)


def _synthesize_impact(duration=0.3, sample_rate=SAMPLE_RATE):
    """Low-frequency thump with noise — for emphasis/impact moments."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    tone = np.sin(2 * np.pi * 60 * t)
    noise = np.random.normal(0, 0.4, len(t))
    signal = 0.8 * tone + 0.2 * noise
    envelope = np.exp(-t * 8)
    signal = signal * envelope
    signal = signal / np.max(np.abs(signal))
    signal_int16 = (signal * 32767 * 0.85).astype(np.int16)
    return AudioSegment(signal_int16.tobytes(), frame_rate=sample_rate, sample_width=2, channels=1)


def _ensure_sfx_exists(path, synth_fn, label):
    if os.path.exists(path):
        return path
    os.makedirs(AUDIO_ASSETS_DIR, exist_ok=True)
    print(f"Synthesizing placeholder {label} SFX (one-time)...")
    synth_fn().export(path, format="wav")
    print(f"✅ {label} SFX saved to {path}")
    return path


def ensure_pop_asset_exists():
    return _ensure_sfx_exists(POP_PATH, _synthesize_pop, "pop")


def ensure_impact_asset_exists():
    return _ensure_sfx_exists(IMPACT_PATH, _synthesize_impact, "impact")


def pair_whoosh_with_zoom_commands(zoom_commands, every_nth=1):
    """
    Given a list of zoom_in/zoom_out commands (same format style_matcher.py
    produces), returns a new list of add_audio commands — a whoosh paired
    with every Nth zoom (every_nth=1 means every single one; every_nth=3
    means only every 3rd zoom gets a whoosh).

    DEFAULT CHANGED AFTER REAL TESTING: pairing a whoosh with literally
    every zoom felt repetitive/annoying. Real sound design is selective —
    used for emphasis, not automatically on every cut. style_matcher.py
    calls this with every_nth=WHOOSH_EVERY_NTH_BEAT (currently 3), not the
    default of 1 shown here.
    """
    ensure_whoosh_asset_exists()

    zoom_only = [cmd for cmd in zoom_commands if cmd["action"] in ("zoom_in", "zoom_out")]

    whoosh_commands = []
    for i, cmd in enumerate(zoom_only):
        if i % every_nth != 0:
            continue
        whoosh_commands.append({
            "timestamp": cmd["timestamp"],
            "action": "add_audio",
            "parameters": {
                "audio_file": WHOOSH_FILENAME,
                "source": "auto_sound_design",  # flags this as automatic, not user-specified
            },
        })

    return whoosh_commands


if __name__ == "__main__":
    # Standalone test — just synthesize and save the whoosh, no pairing logic
    path = ensure_whoosh_asset_exists()
    print(f"Test complete. Whoosh file at: {path}")