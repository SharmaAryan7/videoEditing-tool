"""
executor.py

PURPOSE:
This is the REAL executor. It reads a finished data/specs/timeline_spec.json
(produced by brain/timeline_spec_builder.py) and renders it into an actual
video file with MoviePy — no more hardcoded test values.

It does three jobs:

1. ASSEMBLE THE BASE TIMELINE
   Cuts the source video down to exactly the `segments_to_keep` ranges and
   concatenates them in order. This is what actually performs the silence
   removal decided upstream.

2. APPLY EFFECTS AT THEIR MAPPED TIMESTAMPS
   Every entry in `effects` already carries a `new_timestamp` — its correct
   position on the POST-removal timeline (computed by timeline_spec_builder).
   This stage locates which kept segment each effect's timestamp falls
   inside, slices that segment at the effect's local start/end, and applies
   the concrete MoviePy operation to just that slice.

3. BURN IN CAPTIONS (new)
   Every entry in `captions` already carries new_start/new_end — its correct
   position on the POST-removal timeline (computed by timeline_spec_builder,
   including dropping/clamping captions that overlapped removed silence).
   This stage draws each one as a text overlay at the bottom of the frame
   for its new_start -> new_end window, composited on top of the finished
   (effects-applied) timeline.

SUPPORTED EFFECTS (in this MVP):
    zoom_in / zoom_out   -> time-varying resize, center-cropped to keep frame
                             size constant (via CompositeVideoClip)
    fade_in / fade_out    -> vfx.FadeIn / vfx.FadeOut over `duration_seconds`
    speed_up / slow_down  -> vfx.MultiplySpeed(factor) over `duration_seconds`
    add_audio             -> overlays an external audio file at new_timestamp
                             (does not require slicing video, just audio mix)

CAPTION STYLING (defaults, not yet user-configurable — flagged for later):
    Font: first available of a short list of common system font files
          (Windows Arial Bold, macOS Arial Bold, Linux DejaVu Sans Bold).
          If NONE of these exist on the machine, captions are skipped
          entirely with a warning — never crashes the render over styling.
    Size: 5% of video height
    Color: white text, black stroke, for readability over any footage
    Position: horizontally centered, bottom ~10% of frame

NOT YET HANDLED (flagged on purpose, not hidden):
    - `trim_start` / `trim_end` commands, if present in `effects`, are
      skipped with a warning. Nothing upstream generates them from a single
      clip yet, so there's no defined behavior for them here.
    - `editorial_cut_points` (explicit cuts with no known range) are NOT
      applied. This matches timeline_spec_builder's own documented
      assumption — they are informational only for now.
    - speed_up / slow_down changes the duration of the slice it's applied
      to. Any OTHER effect that comes later in the same run and whose
      new_timestamp was computed assuming original (unsped) durations will
      drift slightly out of sync with the rendered output. This executor
      does not recursively re-remap timestamps after a speed change — flagged,
      not silently wrong. Keep speed changes near the end of a clip, or as
      the last effect, to avoid this in practice.
    - Captions with a very short surviving duration (e.g. most of their
      original window fell inside a removed silence gap) are still rendered
      as-is, even if too brief to comfortably read. No minimum-duration
      enforcement yet — flagged, not fixed.

DEFAULTS (used when a parameter isn't specified):
    zoom_amount (zoom_in/zoom_out): 0.15 (15% zoom over the effect window)
    fade/zoom/speed window duration: parameters["duration_seconds"], or a
        fallback of 0.5s if missing (never silently uses 0 — always audible/
        visible)
    speed factor: parameters["factor"], or a fallback of 2.0 (speed_up) /
        0.5 (slow_down) if missing

Expected input:
    data/specs/timeline_spec.json
    The source video referenced by timeline_spec["source_video"]
    Any add_audio files referenced by an effect's parameters["audio_file"],
        looked for in data/assets/audio/<filename> first, then as a literal
        path

Expected output:
    data/output/<source_filename>_final.mp4
"""

import os
import json
import warnings

from moviepy import (
    VideoFileClip,
    AudioFileClip,
    TextClip,
    CompositeVideoClip,
    CompositeAudioClip,
    concatenate_videoclips,
    vfx,
)

SPECS_DIR = os.path.join("data", "specs")
OUTPUT_DIR = os.path.join("data", "output")
AUDIO_ASSETS_DIR = os.path.join("data", "assets", "audio")

DEFAULT_ZOOM_AMOUNT = 0.15          # 15% zoom over the effect's window
DEFAULT_EFFECT_DURATION = 0.5       # seconds, used only if not specified
DEFAULT_SPEED_UP_FACTOR = 2.0
DEFAULT_SLOW_DOWN_FACTOR = 0.5

# Effects that get sliced into the video timeline (need a start + duration
# window on the segment they land in).
WINDOWED_VIDEO_EFFECTS = {"zoom_in", "zoom_out", "fade_in", "fade_out", "speed_up", "slow_down"}
# Effects that are audio-only overlays and don't touch the video timeline.
AUDIO_OVERLAY_EFFECTS = {"add_audio"}
# Effects seen in the spec but not implemented — skipped with a warning,
# never silently ignored.
KNOWN_UNSUPPORTED_EFFECTS = {"trim_start", "trim_end"}

# Caption styling defaults — first existing font wins. Flagged as a future
# configuration point (config/editing_rules.json is the natural home for
# this once we get there).
CAPTION_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
CAPTION_FONT_SIZE_RATIO = 0.05      # relative to video height
CAPTION_BOTTOM_MARGIN_RATIO = 0.10  # relative to video height
CAPTION_STROKE_WIDTH = 2


# ---------------------------------------------------------------------------
# Loading / path resolution
# ---------------------------------------------------------------------------

def load_timeline_spec(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Timeline spec not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_source_video_path(raw_path):
    """
    timeline_spec.json may have been generated on Windows (backslashes).
    Normalize to the current OS's separators and resolve relative to the
    project root (cwd when this script is run).
    """
    normalized = raw_path.replace("\\", os.sep).replace("/", os.sep)
    return normalized


def resolve_audio_asset_path(audio_file):
    """
    Looks for an add_audio file first in data/assets/audio/<name>, then as
    a literal path (relative or absolute) exactly as given.
    Returns None (with a warning) if it can't be found anywhere — a missing
    sound effect should never crash the whole render.
    """
    candidate = os.path.join(AUDIO_ASSETS_DIR, audio_file)
    if os.path.exists(candidate):
        return candidate
    if os.path.exists(audio_file):
        return audio_file
    warnings.warn(
        f"add_audio file '{audio_file}' not found in '{AUDIO_ASSETS_DIR}' or "
        f"as a literal path. Skipping this audio overlay."
    )
    return None


def find_caption_font():
    """Returns the first existing font file from CAPTION_FONT_CANDIDATES,
    or None if none exist on this machine."""
    for path in CAPTION_FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Segment assembly
# ---------------------------------------------------------------------------

def build_segment_records(source_clip, segments_to_keep):
    """
    Cuts the source clip into the kept segments and computes each one's
    position on the NEW (post-removal) timeline by accumulating durations
    in order — the same logic timeline_spec_builder used to compute
    new_timestamp for effects, so the two stay consistent.
    """
    records = []
    cursor = 0.0
    for seg in segments_to_keep:
        start, end = seg["start"], seg["end"]
        duration = round(end - start, 2)
        subclip = source_clip.subclipped(start, end)
        records.append({
            "original_start": start,
            "original_end": end,
            "new_start": round(cursor, 2),
            "new_end": round(cursor + duration, 2),
            "clip": subclip,
            "effects": [],  # filled in by assign_effects_to_segments
        })
        cursor += duration
    return records


def assign_effects_to_segments(records, effects):
    """
    Buckets each windowed-video effect into whichever segment's
    [new_start, new_end) range contains its new_timestamp, and computes its
    LOCAL offset within that segment. Effects that don't land cleanly inside
    any segment (shouldn't normally happen, since timeline_spec_builder
    clamps to segment boundaries) are dropped with a warning rather than
    silently lost.
    """
    unassigned = []
    for effect in effects:
        action = effect["action"]
        if action in AUDIO_OVERLAY_EFFECTS:
            continue  # handled separately, not tied to a video segment
        if action in KNOWN_UNSUPPORTED_EFFECTS:
            warnings.warn(f"'{action}' is not implemented in the executor yet — skipping.")
            continue
        if action not in WINDOWED_VIDEO_EFFECTS:
            warnings.warn(f"Unrecognized effect action '{action}' — skipping.")
            continue

        ts = effect["new_timestamp"]
        placed = False
        for record in records:
            if record["new_start"] <= ts < record["new_end"] or (
                ts == record["new_end"] and record is records[-1]
            ):
                local_offset = round(ts - record["new_start"], 2)
                record["effects"].append({**effect, "local_offset": local_offset})
                placed = True
                break
        if not placed:
            unassigned.append(effect)

    if unassigned:
        warnings.warn(
            f"{len(unassigned)} effect(s) had a new_timestamp outside every kept "
            f"segment and were skipped: {[e.get('action') for e in unassigned]}"
        )
    return records


# ---------------------------------------------------------------------------
# Effect application
# ---------------------------------------------------------------------------

def _get_duration(params, fallback=DEFAULT_EFFECT_DURATION):
    return params.get("duration_seconds", fallback)


def apply_zoom(clip, direction, zoom_amount=DEFAULT_ZOOM_AMOUNT):
    """Time-varying resize, recomposited at the original frame size so it
    reads as a zoom rather than a resized/cropped frame."""
    duration = clip.duration
    w, h = clip.size
    if duration <= 0:
        return clip

    if direction == "zoom_in":
        scale_fn = lambda t: 1 + zoom_amount * (t / duration)
    else:  # zoom_out
        scale_fn = lambda t: (1 + zoom_amount) - zoom_amount * (t / duration)

    resized = clip.resized(scale_fn)
    return CompositeVideoClip([resized.with_position("center")], size=(w, h)).with_duration(duration)


def apply_fade(clip, direction, duration):
    duration = min(duration, clip.duration)  # never fade longer than the slice itself
    if direction == "fade_in":
        return clip.with_effects([vfx.FadeIn(duration)])
    return clip.with_effects([vfx.FadeOut(duration)])


def apply_speed(clip, direction, factor):
    if factor <= 0:
        warnings.warn(f"Invalid speed factor {factor} — skipping speed change.")
        return clip
    return clip.with_effects([vfx.MultiplySpeed(factor)])


def process_segment(record):
    """
    Splits a kept segment's clip at each of its effects' local start/end
    boundaries, applies the matching operation to the relevant slice, and
    reassembles the pieces in order. Segments with no effects are returned
    untouched.
    """
    clip = record["clip"]
    effects = sorted(record["effects"], key=lambda e: e["local_offset"])

    if not effects:
        return clip

    pieces = []
    cursor = 0.0

    for effect in effects:
        action = effect["action"]
        params = effect.get("parameters", {})
        local_start = effect["local_offset"]

        if local_start < cursor:
            warnings.warn(
                f"Overlapping effects detected in segment starting at "
                f"{record['original_start']}s (effect '{action}' at local "
                f"offset {local_start}s falls before the previous effect's "
                f"window ended at {cursor}s). Applying anyway, in order — "
                f"result may look unexpected."
            )
            local_start = cursor

        duration = _get_duration(params)
        local_end = min(local_start + duration, clip.duration)
        if local_end <= local_start:
            continue

        if local_start > cursor:
            pieces.append(clip.subclipped(cursor, local_start))

        window_clip = clip.subclipped(local_start, local_end)
        if action in ("zoom_in", "zoom_out"):
            window_clip = apply_zoom(window_clip, action, params.get("zoom_amount", DEFAULT_ZOOM_AMOUNT))
        elif action in ("fade_in", "fade_out"):
            window_clip = apply_fade(window_clip, action, duration)
        elif action == "speed_up":
            factor = params.get("factor", DEFAULT_SPEED_UP_FACTOR)
            window_clip = apply_speed(window_clip, action, factor)
        elif action == "slow_down":
            factor = params.get("factor", DEFAULT_SLOW_DOWN_FACTOR)
            window_clip = apply_speed(window_clip, action, factor)

        pieces.append(window_clip)
        cursor = local_end

    if cursor < clip.duration:
        pieces.append(clip.subclipped(cursor, clip.duration))

    if not pieces:
        return clip
    if len(pieces) == 1:
        return pieces[0]
    return concatenate_videoclips(pieces)


# ---------------------------------------------------------------------------
# Audio overlays (add_audio)
# ---------------------------------------------------------------------------

def build_audio_overlay_clips(effects):
    """
    Returns a list of positioned AudioFileClips for every add_audio effect,
    ready to be mixed into the final timeline's audio with CompositeAudioClip.
    Missing files are skipped (warned), never fatal.
    """
    overlays = []
    for effect in effects:
        if effect["action"] != "add_audio":
            continue
        params = effect.get("parameters", {})
        audio_file = params.get("audio_file")
        if not audio_file:
            warnings.warn("add_audio effect missing 'audio_file' parameter — skipping.")
            continue

        resolved = resolve_audio_asset_path(audio_file)
        if resolved is None:
            continue

        try:
            audio_clip = AudioFileClip(resolved).with_start(effect["new_timestamp"])
            overlays.append(audio_clip)
        except Exception as e:
            warnings.warn(f"Could not load audio overlay '{resolved}': {e}. Skipping.")

    return overlays


# ---------------------------------------------------------------------------
# Captions (new)
# ---------------------------------------------------------------------------

def build_caption_clips(captions, video_size):
    """
    Builds a positioned TextClip for each caption entry, ready to be
    composited on top of the finished timeline. Returns an empty list
    (with a warning) if no usable font is found on this machine — captions
    are supplementary and should never crash the whole render.
    """
    if not captions:
        return []

    font_path = find_caption_font()
    if font_path is None:
        warnings.warn(
            "No caption font file found on this machine (checked: "
            f"{CAPTION_FONT_CANDIDATES}). Skipping all captions."
        )
        return []

    width, height = video_size
    font_size = max(12, int(height * CAPTION_FONT_SIZE_RATIO))
    bottom_margin = int(height * CAPTION_BOTTOM_MARGIN_RATIO)

    clips = []
    for cap in captions:
        duration = round(cap["new_end"] - cap["new_start"], 2)
        if duration <= 0:
            continue  # shouldn't happen (timeline_spec_builder already drops these), but never trust blindly

        try:
            text_clip = (
                TextClip(
                    font=font_path,
                    text=cap["text"],
                    font_size=font_size,
                    color="white",
                    stroke_color="black",
                    stroke_width=CAPTION_STROKE_WIDTH,
                    method="caption",
                    size=(int(width * 0.9), None),  # wrap within 90% of frame width
                    text_align="center",
                )
                .with_start(cap["new_start"])
                .with_duration(duration)
                .with_position(("center", height - bottom_margin - font_size * 2))
            )
            clips.append(text_clip)
        except Exception as e:
            warnings.warn(f"Could not render caption '{cap['text'][:30]}...': {e}. Skipping this caption.")

    return clips


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_video(timeline_spec_path, output_path=None):
    spec = load_timeline_spec(timeline_spec_path)

    source_video_path = resolve_source_video_path(spec["source_video"])
    if not os.path.exists(source_video_path):
        raise FileNotFoundError(
            f"Source video not found: {source_video_path}\n"
            f"(as referenced by timeline_spec.json's 'source_video' field)"
        )

    print(f"Loading source video: {source_video_path}")
    source_clip = VideoFileClip(source_video_path)

    segments_to_keep = spec.get("segments_to_keep", [])
    if not segments_to_keep:
        raise ValueError("timeline_spec.json has no segments_to_keep — nothing to render.")

    print(f"Building {len(segments_to_keep)} kept segment(s)...")
    records = build_segment_records(source_clip, segments_to_keep)

    effects = spec.get("effects", [])
    records = assign_effects_to_segments(records, effects)

    print("Applying effects to their segments...")
    processed_clips = [process_segment(r) for r in records]

    print("Concatenating segments into final timeline...")
    final_clip = concatenate_videoclips(processed_clips)

    # Captions: composited on top of the finished (effects-applied) timeline
    captions = spec.get("captions", [])
    if captions:
        print(f"Building {len(captions)} caption clip(s)...")
        caption_clips = build_caption_clips(captions, final_clip.size)
        if caption_clips:
            print(f"Compositing {len(caption_clips)} caption(s) onto the timeline...")
            final_clip = CompositeVideoClip([final_clip, *caption_clips])

    audio_overlays = build_audio_overlay_clips(effects)
    if audio_overlays:
        print(f"Mixing in {len(audio_overlays)} audio overlay(s)...")
        base_audio = final_clip.audio
        all_audio = ([base_audio] if base_audio is not None else []) + audio_overlays
        final_clip = final_clip.with_audio(CompositeAudioClip(all_audio))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if output_path is None:
        source_filename = os.path.splitext(os.path.basename(source_video_path))[0]
        output_path = os.path.join(OUTPUT_DIR, f"{source_filename}_final.mp4")

    expected_duration = spec.get("final_duration_seconds")
    actual_duration = round(final_clip.duration, 2)
    if expected_duration is not None and abs(actual_duration - expected_duration) > 0.5:
        warnings.warn(
            f"Rendered duration ({actual_duration}s) differs from timeline_spec's "
            f"final_duration_seconds ({expected_duration}s) by more than 0.5s — "
            f"likely due to a speed_up/slow_down effect changing a segment's length. "
            f"See the module docstring's note on speed-change drift."
        )

    print(f"Exporting to {output_path} ...")
    final_clip.write_videofile(output_path, codec="libx264", audio_codec="aac")

    source_clip.close()
    final_clip.close()

    print(f"\n✅ Done. Final duration: {actual_duration}s. Check {output_path}")
    return output_path


if __name__ == "__main__":
    timeline_spec_path = os.path.join(SPECS_DIR, "timeline_spec.json")
    build_video(timeline_spec_path)