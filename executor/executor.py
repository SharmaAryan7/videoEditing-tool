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
    black_and_white        -> vfx.BlackAndWhite() over `duration_seconds`
    mirror_horizontal      -> vfx.MirrorX() over `duration_seconds`
    rotate                 -> vfx.Rotate(angle) over `duration_seconds`,
                             parameters.angle in degrees (default 180)
    invert_colors           -> vfx.InvertColors() over `duration_seconds`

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
import numpy as np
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
    afx,
)

SPECS_DIR = os.path.join("data", "specs")
OUTPUT_DIR = os.path.join("data", "output")
AUDIO_ASSETS_DIR = os.path.join("data", "assets", "audio")

DEFAULT_ZOOM_AMOUNT = 0.15          # 15% zoom over the effect's window
DEFAULT_EFFECT_DURATION = 0.5       # seconds, used only if not specified
DEFAULT_SPEED_UP_FACTOR = 2.0
DEFAULT_SLOW_DOWN_FACTOR = 0.5
DEFAULT_ROTATE_ANGLE = 180          # sensible default for a vague "rotate it" / "upside down" request

# Effects that get sliced into the video timeline (need a start + duration
# window on the segment they land in).
# Effects that get sliced into the video timeline (need a start + duration
# window on the segment they land in). Built from the simple-effects
# registry PLUS the special-handling effects (zoom/fade/speed) — adding a
# new simple effect to SIMPLE_VFX_EFFECTS above automatically registers it
# here too, no separate list to keep in sync.
_SPECIAL_HANDLING_EFFECTS = {"zoom_in", "zoom_out", "fade_in", "fade_out", "speed_up", "slow_down"}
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

# Named caption style bundles — "set_caption_style" picks one of these,
# or overrides position directly. y_ratio is measured from the top.
CAPTION_STYLE_PRESETS = {
    "default": {"font_size_ratio": CAPTION_FONT_SIZE_RATIO, "position": "bottom"},
    "podcast": {"font_size_ratio": 0.065, "position": "center"},
    "social": {"font_size_ratio": 0.045, "position": "bottom"},
}
CAPTION_POSITION_Y_RATIO = {"top": 0.12, "center": 0.5, "bottom": 0.85}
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


_KNOWN_SYNTHESIZED_SFX = {
    "whoosh_synthesized.wav": "ensure_whoosh_asset_exists",
    "pop_synthesized.wav": "ensure_pop_asset_exists",
    "impact_synthesized.wav": "ensure_impact_asset_exists",
}


def resolve_audio_asset_path(audio_file):
    """
    Looks for an add_audio file first in data/assets/audio/<name>, then as
    a literal path (relative or absolute) exactly as given. If the request
    matches one of our known synthesized SFX names, generates it on demand
    if missing. Returns None (with a warning) if it can't be found or made
    — a missing sound effect should never crash the whole render.
    """
    candidate = os.path.join(AUDIO_ASSETS_DIR, audio_file)
    if os.path.exists(candidate):
        return candidate

    if audio_file in _KNOWN_SYNTHESIZED_SFX:
        import brain.sound_designer as sd
        return getattr(sd, _KNOWN_SYNTHESIZED_SFX[audio_file])()

    if os.path.exists(audio_file):
        return audio_file
    warnings.warn(
        f"add_audio file '{audio_file}' not found in '{AUDIO_ASSETS_DIR}' or "
        f"as a literal path. Skipping this audio overlay."
    )
    return None


def _normalize_audio(moviepy_audio_clip):
    """
    Evens out volume across the whole track using pydub's normalize.
    Round-trips through a temp wav (same pattern used elsewhere in this
    codebase, e.g. footage_analyzer.py's silence detection) since pydub
    and MoviePy don't share an in-memory audio format.
    """
    from pydub import AudioSegment
    from pydub.effects import normalize as pydub_normalize
    from moviepy import AudioFileClip

    temp_path = os.path.join(OUTPUT_DIR, "_temp_normalize.wav")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    moviepy_audio_clip.write_audiofile(temp_path, logger=None)

    segment = pydub_normalize(AudioSegment.from_wav(temp_path))
    segment.export(temp_path, format="wav")

    normalized_clip = AudioFileClip(temp_path)
    return normalized_clip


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
        if action == "add_text":
            continue  # handled separately, see build_text_overlay_clips
        if action in ("normalize_audio", "audio_fade_in", "audio_fade_out", "crop",
                      "add_watermark", "set_caption_style", "resize_aspect_ratio",
                      "progress_bar", "add_image_overlay", "add_video_overlay", "picture_in_picture"):
            continue  # whole-video/overlay ops, handled separately in build_video
        if action in KNOWN_UNSUPPORTED_EFFECTS:
            warnings.warn(f"'{action}' is not implemented in the executor yet — skipping.")
            continue
        if action not in _SPECIAL_HANDLING_EFFECTS and action not in SIMPLE_VFX_EFFECTS:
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
    # Accept "duration" as a fallback alias for "duration_seconds" — a real
    # bug was found where Gemini sometimes used "duration" instead of the
    # correct key, silently causing every affected effect to use the
    # default duration instead of the user's actual requested value.
    # prompt_enhancer.py's system instruction now explicitly requires
    # "duration_seconds", but this stays as a defensive safety net.
    if "duration_seconds" in params:
        return params["duration_seconds"]
    if "duration" in params:
        warnings.warn(
            f"Effect parameters used 'duration' instead of 'duration_seconds' "
            f"— using it anyway, but this indicates prompt_enhancer.py's output "
            f"drifted from the expected key name."
        )
        return params["duration"]
    return fallback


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


# ---------------------------------------------------------------------------
# Simple effect registry
#
# Every effect here is "apply ONE MoviePy vfx to a window, no special
# handling needed" — adding a new one of these is a single line, not a new
# function + a new elif branch + a new set entry. Effects with genuinely
# different mechanics (zoom's time-varying scale, fade's duration clamping,
# speed's factor validation) stay as their own functions above, since
# forcing them into this table would hide real behavioral differences, not
# simplify anything.
#
# Each entry: action_name -> function(clip, params) -> transformed_clip
# ---------------------------------------------------------------------------
SIMPLE_VFX_EFFECTS = {
    "black_and_white": lambda clip, params: clip.with_effects([vfx.BlackAndWhite()]),
    "mirror_horizontal": lambda clip, params: clip.with_effects([vfx.MirrorX()]),
    "mirror_vertical": lambda clip, params: clip.with_effects([vfx.MirrorY()]),
    "invert_colors": lambda clip, params: clip.with_effects([vfx.InvertColors()]),
    "rotate": lambda clip, params: clip.with_effects(
        [vfx.Rotate(params.get("angle", DEFAULT_ROTATE_ANGLE))]
    ),
    "reverse": lambda clip, params: clip.with_effects([vfx.TimeMirror()]),
    # LumContrast(lum, contrast, contrast_thr) — verified defaults are
    # lum=0, contrast=0 (no-op), contrast_thr=127. Positive lum brightens,
    # positive contrast increases contrast.
    "brightness": lambda clip, params: clip.with_effects(
        [vfx.LumContrast(lum=params.get("amount", 40))]
    ),
    "contrast": lambda clip, params: clip.with_effects(
        [vfx.LumContrast(contrast=params.get("amount", 50))]
    ),
    # GammaCorrection(gamma) — verified. >1 brightens midtones (simulates
    # exposure boost), <1 darkens them.
    "exposure": lambda clip, params: clip.with_effects(
        [vfx.GammaCorrection(params.get("gamma", 1.5))]
    ),
    # Temperature: no single verified MoviePy built-in does true warm/cool
    # (MultiplyColor is a uniform factor, not per-channel) — this shifts
    # R up / B down (or vice versa for cool) per-frame via numpy, clipped
    # to valid 0-255 range.
    "temperature": lambda clip, params: clip.image_transform(
        lambda frame: _shift_temperature(frame, params.get("warmth", 30))
    ),
    "saturation": lambda clip, params: clip.image_transform(
        lambda frame: _adjust_saturation(frame, params.get("factor", 1.5))
    ),
    "blur": lambda clip, params: clip.image_transform(
        lambda frame: _apply_blur(frame, params.get("radius", 8))
    ),
}


def _adjust_saturation(frame, factor):
    """RGB -> HSV -> scale saturation channel -> back to RGB. Vectorized
    via matplotlib's colorsys, clipped to valid range."""
    from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
    hsv = rgb_to_hsv(frame / 255.0)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 1)
    return (hsv_to_rgb(hsv) * 255).astype(np.uint8)


def _apply_blur(frame, radius):
    """Gaussian blur via PIL (already a MoviePy dependency, no new install)."""
    from PIL import Image, ImageFilter
    return np.array(Image.fromarray(frame).filter(ImageFilter.GaussianBlur(radius)))


def _shift_temperature(frame, warmth):
    """Shifts a frame's R/B channels in opposite directions for a warm
    (positive warmth) or cool (negative warmth) tint. Frame is HxWx3 uint8."""
    shifted = frame.astype(np.int16)
    shifted[:, :, 0] = np.clip(shifted[:, :, 0] + warmth, 0, 255)   # R
    shifted[:, :, 2] = np.clip(shifted[:, :, 2] - warmth, 0, 255)   # B
    return shifted.astype(np.uint8)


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
        elif action in SIMPLE_VFX_EFFECTS:
            # Every simple registered effect (black_and_white, mirror_*,
            # rotate, invert_colors, reverse, brightness, contrast,
            # exposure, and any new ones added to the registry) is applied
            # here with zero extra code needed per effect.
            window_clip = SIMPLE_VFX_EFFECTS[action](window_clip, params)
        elif action == "freeze_frame":
            # Holds the window's own first frame for its full duration —
            # different mechanics than the registry effects above (which
            # transform a moving slice), so it gets its own branch.
            window_clip = window_clip.with_effects([vfx.Freeze(t=0, freeze_duration=window_clip.duration)])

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

def build_caption_clips(captions, video_size, style=None):
    """
    Builds a positioned TextClip for each caption entry, ready to be
    composited on top of the finished timeline. Returns an empty list
    (with a warning) if no usable font is found on this machine — captions
    are supplementary and should never crash the whole render.

    style: optional dict with "font_size_ratio" and/or "position"
    ("top"/"center"/"bottom"). Defaults to the original bottom-caption
    look if not given, so existing behavior is unchanged when unused.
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

    style = style or {}
    width, height = video_size
    font_size = max(12, int(height * style.get("font_size_ratio", CAPTION_FONT_SIZE_RATIO)))
    position = style.get("position", "bottom")
    y_ratio = CAPTION_POSITION_Y_RATIO.get(position, CAPTION_POSITION_Y_RATIO["bottom"])
    # Explicit canvas height, not auto-calculated — auto-sizing was cutting
    # off descenders (g, y, p) because it left no margin below the baseline.
    caption_box_height = int(font_size * 2.2)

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
                    color=cap.get("color") or "white",
                    stroke_color="black",
                    stroke_width=CAPTION_STROKE_WIDTH,
                    method="caption",
                    size=(int(width * 0.9), caption_box_height),  # explicit height — see fix note above
                    text_align="center",
                    vertical_align="center",
                )
                .with_start(cap["new_start"])
                .with_duration(duration)
                .with_position(("center", int(height * y_ratio) - caption_box_height // 2))
            )
            clips.append(text_clip)
        except Exception as e:
            warnings.warn(f"Could not render caption '{cap['text'][:30]}...': {e}. Skipping this caption.")

    return clips


def build_text_overlay_clips(effects, video_size):
    """
    Builds TextClips for 'add_text' commands — custom text at any position,
    not tied to auto-generated captions. Reuses the same font-finding logic
    as captions since the rendering need is identical.
    """
    text_effects = [e for e in effects if e["action"] == "add_text"]
    if not text_effects:
        return []

    font_path = find_caption_font()
    if font_path is None:
        warnings.warn("No font found — skipping all text overlays.")
        return []

    width, height = video_size
    font_size = max(12, int(height * CAPTION_FONT_SIZE_RATIO))
    y_positions = {"top": int(height * 0.1), "center": int(height / 2 - font_size), "bottom": int(height * 0.75)}

    clips = []
    for effect in text_effects:
        params = effect.get("parameters", {})
        text = params.get("text", "").strip()
        if not text:
            warnings.warn("add_text effect missing 'text' parameter — skipping.")
            continue
        duration = _get_duration(params)
        y = y_positions.get(params.get("position", "center"), y_positions["center"])
        animation = params.get("animation", "none")
        try:
            clip = (
                TextClip(
                    font=font_path, text=text, font_size=font_size, color="white",
                    stroke_color="black", stroke_width=CAPTION_STROKE_WIDTH,
                    method="caption", size=(int(width * 0.9), int(font_size * 2.2)),
                    text_align="center", vertical_align="center",
                ).with_start(effect["new_timestamp"]).with_duration(duration).with_position(("center", y))
            )
            if animation == "fade":
                clip = clip.with_effects([vfx.FadeIn(min(0.4, duration / 2))])
            elif animation == "pop":
                # Scale up from 70% to 100% over the first 0.25s — reuses
                # the same time-varying resize technique as apply_zoom.
                pop_duration = min(0.25, duration / 2)
                scale_fn = lambda t: 0.7 + 0.3 * min(t / pop_duration, 1.0)
                clip = clip.resized(scale_fn)
            clips.append(clip)
        except Exception as e:
            warnings.warn(f"Could not render text overlay '{text[:30]}...': {e}. Skipping.")
    return clips


WATERMARK_ASSETS_DIR = os.path.join("data", "assets", "images")
WATERMARK_POSITIONS = {
    "top-left": lambda w, h, iw, ih: (20, 20),
    "top-right": lambda w, h, iw, ih: (w - iw - 20, 20),
    "bottom-left": lambda w, h, iw, ih: (20, h - ih - 20),
    "bottom-right": lambda w, h, iw, ih: (w - iw - 20, h - ih - 20),
}


def build_watermark_clip(effects, video_size, video_duration):
    """
    Builds a persistent logo/watermark ImageClip from an 'add_watermark'
    command, if present. The image file is looked up the same way
    add_audio's files are (data/assets/images/ first, then a literal path)
    — a missing image should never crash the whole render.
    """
    cmd = next((e for e in effects if e["action"] == "add_watermark"), None)
    if cmd is None:
        return None

    params = cmd.get("parameters", {})
    image_path = params.get("image_path")
    if not image_path:
        warnings.warn("add_watermark given with no image_path — skipping.")
        return None

    candidate = os.path.join(WATERMARK_ASSETS_DIR, image_path)
    resolved = candidate if os.path.exists(candidate) else (image_path if os.path.exists(image_path) else None)
    if resolved is None:
        warnings.warn(f"Watermark image '{image_path}' not found in '{WATERMARK_ASSETS_DIR}' or as a literal path. Skipping.")
        return None

    try:
        from moviepy import ImageClip
        width, height = video_size
        img_clip = ImageClip(resolved).with_duration(video_duration)
        # Cap watermark width at 15% of frame width so it stays a corner
        # mark, not something that dominates the frame.
        max_w = int(width * 0.15)
        if img_clip.w > max_w:
            img_clip = img_clip.resized(width=max_w)
        position_fn = WATERMARK_POSITIONS.get(params.get("position", "bottom-right"), WATERMARK_POSITIONS["bottom-right"])
        return img_clip.with_position(position_fn(width, height, img_clip.w, img_clip.h))
    except Exception as e:
        warnings.warn(f"Could not load watermark image '{resolved}': {e}. Skipping.")
        return None


IMAGE_ASSETS_DIR = os.path.join("data", "assets", "images")
VIDEO_ASSETS_DIR = os.path.join("data", "assets", "video")
OVERLAY_POSITIONS = {
    "top-left": lambda w, h, ow, oh: (20, 20),
    "top-right": lambda w, h, ow, oh: (w - ow - 20, 20),
    "bottom-left": lambda w, h, ow, oh: (20, h - oh - 20),
    "bottom-right": lambda w, h, ow, oh: (w - ow - 20, h - oh - 20),
    "center": lambda w, h, ow, oh: ((w - ow) // 2, (h - oh) // 2),
}


def _resolve_asset(path, assets_dir):
    candidate = os.path.join(assets_dir, path)
    if os.path.exists(candidate):
        return candidate
    return path if os.path.exists(path) else None


def build_image_video_overlay_clips(effects, video_size):
    """
    Builds overlay clips for 'add_image_overlay', 'add_video_overlay', and
    'picture_in_picture' — all follow the same pattern as the watermark
    (user-supplied asset, looked up in data/assets/, positioned + timed).
    PiP additionally scales the clip down so it reads as a small inset,
    not a full-frame takeover.
    """
    width, height = video_size
    clips = []
    for effect in effects:
        action = effect["action"]
        if action not in ("add_image_overlay", "add_video_overlay", "picture_in_picture"):
            continue
        params = effect.get("parameters", {})
        path_key = "image_path" if action == "add_image_overlay" else "video_path"
        asset_path = params.get(path_key)
        if not asset_path:
            warnings.warn(f"'{action}' given with no {path_key} — skipping.")
            continue

        assets_dir = IMAGE_ASSETS_DIR if action == "add_image_overlay" else VIDEO_ASSETS_DIR
        resolved = _resolve_asset(asset_path, assets_dir)
        if resolved is None:
            warnings.warn(f"'{action}' asset '{asset_path}' not found in '{assets_dir}' or as a literal path. Skipping.")
            continue

        from moviepy import ImageClip
        duration = _get_duration(params, fallback=2.0)
        try:
            if action == "add_image_overlay":
                clip = ImageClip(resolved).with_duration(duration)
            else:
                clip = VideoFileClip(resolved).subclipped(0, min(duration, VideoFileClip(resolved).duration))

            if action == "picture_in_picture":
                clip = clip.resized(width=int(width * 0.35))  # small inset, not full-frame

            position_fn = OVERLAY_POSITIONS.get(params.get("position", "center"), OVERLAY_POSITIONS["center"])
            clip = (
                clip.with_start(effect["new_timestamp"])
                .with_position(position_fn(width, height, clip.w, clip.h))
            )
            clips.append(clip)
        except Exception as e:
            warnings.warn(f"Could not build '{action}' from '{resolved}': {e}. Skipping.")
    return clips


def build_progress_bar_clip(effects, video_size, video_duration):
    """
    Builds a simple bottom-of-frame bar that fills left-to-right over the
    whole video's duration. Draws its own frames directly via numpy rather
    than relying on uncertain time-varying resize semantics — safer and
    fully within our control.
    """
    if not any(e["action"] == "progress_bar" for e in effects):
        return None

    from moviepy import VideoClip
    width, height = video_size
    bar_height = max(4, int(height * 0.008))
    y = height - bar_height - 10

    def make_frame(t):
        frame = np.zeros((bar_height, width, 3), dtype=np.uint8)
        filled = int(width * min(t / video_duration, 1.0)) if video_duration > 0 else 0
        frame[:, :filled] = (37, 99, 235)  # blue
        return frame

    return VideoClip(make_frame, duration=video_duration).with_position((0, y))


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

    # Captions + text overlays: composited on top of the finished timeline
    captions = spec.get("captions", [])
    overlay_clips = []
    if captions:
        style_cmd = next((e for e in effects if e["action"] == "set_caption_style"), None)
        style = None
        if style_cmd:
            p = style_cmd.get("parameters", {})
            style = CAPTION_STYLE_PRESETS.get(p.get("template"), {}).copy()
            if p.get("position"):
                style["position"] = p["position"]
        print(f"Building {len(captions)} caption clip(s)...")
        overlay_clips += build_caption_clips(captions, final_clip.size, style=style)
    text_overlays = build_text_overlay_clips(effects, final_clip.size)
    if text_overlays:
        print(f"Building {len(text_overlays)} text overlay(s)...")
        overlay_clips += text_overlays
    watermark_clip = build_watermark_clip(effects, final_clip.size, final_clip.duration)
    if watermark_clip:
        print("Adding watermark...")
        overlay_clips.append(watermark_clip)
    media_overlays = build_image_video_overlay_clips(effects, final_clip.size)
    if media_overlays:
        print(f"Building {len(media_overlays)} image/video overlay(s)...")
        overlay_clips += media_overlays
    progress_bar_clip = build_progress_bar_clip(effects, final_clip.size, final_clip.duration)
    if progress_bar_clip:
        print("Adding progress bar...")
        overlay_clips.append(progress_bar_clip)
    if overlay_clips:
        print(f"Compositing {len(overlay_clips)} overlay(s) onto the timeline...")
        final_clip = CompositeVideoClip([final_clip, *overlay_clips])

    audio_overlays = build_audio_overlay_clips(effects)
    if audio_overlays:
        print(f"Mixing in {len(audio_overlays)} audio overlay(s)...")
        base_audio = final_clip.audio
        all_audio = ([base_audio] if base_audio is not None else []) + audio_overlays
        final_clip = final_clip.with_audio(CompositeAudioClip(all_audio))

    if any(e["action"] == "normalize_audio" for e in effects) and final_clip.audio is not None:
        final_clip = final_clip.with_audio(_normalize_audio(final_clip.audio))

    fade_in_cmd = next((e for e in effects if e["action"] == "audio_fade_in"), None)
    fade_out_cmd = next((e for e in effects if e["action"] == "audio_fade_out"), None)
    if (fade_in_cmd or fade_out_cmd) and final_clip.audio is not None:
        audio_effects = []
        if fade_in_cmd:
            audio_effects.append(afx.AudioFadeIn(fade_in_cmd.get("parameters", {}).get("duration_seconds", 1.0)))
        if fade_out_cmd:
            audio_effects.append(afx.AudioFadeOut(fade_out_cmd.get("parameters", {}).get("duration_seconds", 1.0)))
        final_clip = final_clip.with_audio(final_clip.audio.with_effects(audio_effects))

    crop_cmd = next((e for e in effects if e["action"] == "crop"), None)
    if crop_cmd:
        percent = crop_cmd.get("parameters", {}).get("percent", 5) / 100
        w, h = final_clip.size
        final_clip = final_clip.with_effects([vfx.Crop(
            x1=int(w * percent), y1=int(h * percent),
            x2=int(w * (1 - percent)), y2=int(h * (1 - percent)),
        )])

    resize_cmd = next((e for e in effects if e["action"] == "resize_aspect_ratio"), None)
    if resize_cmd:
        ratio_str = resize_cmd.get("parameters", {}).get("ratio", "9:16")
        try:
            rw, rh = (float(x) for x in ratio_str.split(":"))
            target_ratio = rw / rh
            w, h = final_clip.size
            current_ratio = w / h
            # Center-crop to the target ratio (matches the spec's own
            # example: "convert 16:9 into 9:16" — cropping, not padding).
            if current_ratio > target_ratio:
                new_w = int(h * target_ratio)
                x_off = (w - new_w) // 2
                final_clip = final_clip.with_effects([vfx.Crop(x1=x_off, x2=x_off + new_w, y1=0, y2=h)])
            else:
                new_h = int(w / target_ratio)
                y_off = (h - new_h) // 2
                final_clip = final_clip.with_effects([vfx.Crop(x1=0, x2=w, y1=y_off, y2=y_off + new_h)])
        except (ValueError, ZeroDivisionError):
            warnings.warn(f"Could not parse resize_aspect_ratio '{ratio_str}' — skipping.")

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