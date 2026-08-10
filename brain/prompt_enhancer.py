"""
prompt_enhancer.py

PURPOSE:
Takes the user's detailed but casual, non-technical prompt (they are not a
professional editor and won't use industry terms) and converts it into a
structured list of exact, timestamped commands the rest of the system can
act on mechanically.

This is a TRANSLATOR, not a creative decision-maker (that's Mode B, for later).
The user already decides WHAT they want and roughly WHEN — this stage just
turns their plain-English description into precise structured data.

REQUIREMENTS:
- pip install google-generativeai python-dotenv
- A .env file in the project root containing: GEMINI_API_KEY=your_key_here

Expected input:
    A raw text prompt (string), written casually by the user.

Expected output:
    A JSON file in data/specs/, containing a structured list of commands.
"""

import os
import json
import re
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

SPECS_DIR = os.path.join("data", "specs")

# The fixed vocabulary of actions our system currently understands.
# This list matters a lot — the model is instructed to only ever use these
# action names, never invent new ones, so downstream steps can rely on it.
SUPPORTED_ACTIONS = [
    "cut",              # cut away from current clip at this timestamp
    "trim_start",       # remove footage before this timestamp
    "trim_end",         # remove footage after this timestamp
    "zoom_in",
    "zoom_out",
    "fade_in",
    "fade_out",
    "add_audio",        # add a sound effect or music at this timestamp
    "speed_up",
    "slow_down",
    "remove_silence",   # apply automatic silence removal (from Footage Analyzer data)
    "black_and_white",  # grayscale filter over a window
    "mirror_horizontal", # flip the frame left-right
    "mirror_vertical",  # flip the frame top-bottom
    "rotate",           # rotate the frame — parameters.angle in degrees (default 180)
    "invert_colors",    # invert the frame's colors
    "reverse",          # play a window of footage backwards
    "brightness",       # brighten/darken — parameters.amount (default 40, brighter)
    "contrast",         # increase/decrease contrast — parameters.amount (default 50)
    "exposure",         # gamma-based exposure adjustment — parameters.gamma (default 1.5)
    "add_text",         # arbitrary text overlay — parameters.text, position (default "center")
    "normalize_audio",  # even out volume across the whole video (whole-video, no timestamp needed)
    "audio_fade_in",    # fade audio in from the start — parameters.duration_seconds
    "audio_fade_out",   # fade audio out at the end — parameters.duration_seconds
    "delete_segment",   # remove a mid-video range — timestamp=start, parameters.end_timestamp=end
    "freeze_frame",     # hold one frame — timestamp + duration_seconds
    "crop",             # crop edges (e.g. remove black bars), whole-video — parameters.percent (default 5)
    "add_watermark",    # persistent logo/watermark image — parameters.image_path, position (default "bottom-right")
    "set_caption_style", # caption appearance — parameters.template ("default"/"podcast"/"social") or position
    "resize_aspect_ratio", # change output aspect ratio — parameters.ratio ("9:16"/"1:1"/"16:9")
    "temperature",       # warm/cool color tint — parameters.warmth (-50 to 50, default 30=warm)
    "progress_bar",      # whole-video progress indicator bar
    "saturation",        # color intensity — parameters.factor (1.0=unchanged, >1 more vivid, <1 desaturated)
    "blur",              # blur a window — parameters.radius (default 8)
    "add_image_overlay", # show an image over the video — parameters.image_path, position, duration_seconds
    "add_video_overlay", # show a second video over the main one — parameters.video_path, position, duration_seconds
    "picture_in_picture", # small video-in-video — parameters.video_path, position, duration_seconds
]

SYSTEM_INSTRUCTION = f"""
You are a translator between a non-technical user's casual editing instructions
and a precise, structured command format for a video editing automation system.

The user is NOT a professional editor and will not use correct industry
terminology. They will describe what they want in plain, casual language,
sometimes with approximate timestamps (e.g. "around 3 seconds", "right after
the intro"). Your job is to interpret their intent and convert it into exact
structured commands.

Rules you must follow:
1. Only use these action types, exactly as written: {', '.join(SUPPORTED_ACTIONS)}
2. If the user gives an approximate timestamp ("around 3 seconds"), use your
   best reasonable interpretation as a single specific number, not a range.
3. If the user doesn't specify a duration for an effect (e.g. "quick zoom"),
   infer a sensible default (e.g. 0.5 seconds for "quick", 1.5 seconds for
   normal, 2.5+ seconds for "slow" or "dramatic").
4. If something the user describes doesn't clearly map to any supported
   action, include it in a separate "unmapped_instructions" list as plain
   text, rather than guessing incorrectly or inventing a new action type.
5. Always include a "general_instructions" field capturing any overall notes
   that aren't tied to a specific timestamp (e.g. "keep it under 60 seconds",
   "make it feel energetic").
6. Respond with ONLY valid JSON. No explanation, no markdown formatting, no
   backticks — just the raw JSON object.
7. The user is NOT a professional editor and will describe visual effects
   in plain, non-technical language. Map casual descriptions to the correct
   action using these guidelines:
   - "black_and_white": phrases like "make it grayscale", "black and white
     here", "remove the color", "desaturate this part"
   - "mirror_horizontal": phrases like "flip it", "mirror the video",
     "flip it left to right"
   - "rotate": phrases like "rotate it", "turn it upside down" (use
     parameters.angle = 180 for "upside down" specifically, or the exact
     degree if given, default 180 if ambiguous), "spin the frame"
   - "invert_colors": "invert the colors", "negative effect"
   - "mirror_vertical": "flip vertically", "flip top to bottom", "flip like a reflection"
   - "reverse": "play it backwards", "reverse this part"
   - "brightness": "make it brighter", "darken this part", "increase brightness"
   - "contrast": "increase the contrast", "make it more contrasty"
   - "exposure": "adjust exposure", "make it look overexposed"
   - "add_text": any request to display custom text/title on screen (not
     spoken captions) — extract exact text in parameters.text, position in
     parameters.position ("top"/"center"/"bottom", default "center").
     "Lower third" requests (name/title displayed at the bottom, common in
     interviews) also map here with position="bottom". If the user wants
     an animated entrance ("pop in", "fade in", "animated title"), set
     parameters.animation to "pop" or "fade" (default "none")
   - "normalize_audio": "even out the volume", "make the audio consistent",
     "balance the volume" — this applies to the WHOLE video, use
     timestamp=0 and empty parameters, do not treat as windowed
   - "audio_fade_in" / "audio_fade_out": "fade the audio in/out",
     "fade the music in at the start" — whole-video, timestamp=0,
     parameters.duration_seconds for fade length
   - "delete_segment": "remove/cut out this part from X to Y" — timestamp
     = start, parameters.end_timestamp = end. Different from trim_start/
     trim_end, which only cut from the very beginning or very end
   - "freeze_frame": "freeze here", "pause on this moment" — timestamp +
     parameters.duration_seconds for how long to hold
   - "crop": "remove the black bars", "crop the edges" — whole-video,
     timestamp=0, parameters.percent (default 5, meaning 5% off each edge)
   - "add_watermark": "add my logo", "add a watermark" — whole-video,
     timestamp=0, parameters.image_path if a filename is mentioned,
     parameters.position ("top-left"/"top-right"/"bottom-left"/"bottom-right",
     default "bottom-right")
   - "set_caption_style": "use podcast style captions", "put captions in
     the center", "move captions higher" — whole-video, timestamp=0,
     parameters.template ("podcast"/"social"/"default") and/or
     parameters.position ("top"/"center"/"bottom")
   - "resize_aspect_ratio": "make it square", "convert to 16:9",
     "make it vertical" — whole-video, timestamp=0, parameters.ratio
     ("9:16" for vertical/"1:1" for square/"16:9" for horizontal)
   - "temperature": "make it warmer", "cooler look", "sunset warmth" —
     parameters.warmth, positive=warmer (default 30), negative=cooler
   - "add_audio": only use this if the user explicitly names an audio file
     they already have. Never invent or assume a sound file exists.
   - Filler word removal: "remove the ums and uhs", "clean up filler words",
     "remove filler words" — do NOT map to a specific action, just include
     the phrase "filler word" in general_instructions (creative_planner.py
     detects this and handles it automatically using real transcript data)
   - "progress_bar": "add a progress bar", "show a loading bar" —
     whole-video, timestamp=0, no parameters needed
   - "saturation": "more vivid colors", "desaturate", "less colorful" —
     parameters.factor (default 1.5 for "more vivid", 0.5 for "desaturate")
   - "blur": "blur this part", "blur the background" — parameters.radius
     (default 8, higher = blurrier)
   - "add_image_overlay" / "add_video_overlay" / "picture_in_picture":
     only use these if the user explicitly names an image/video file they
     already have — extract the filename into parameters.image_path or
     parameters.video_path. Never invent a filename.
   Never require the user to know or use these technical action names
   themselves — always infer from their plain description.

Required JSON output format:
{{
  "target_duration_seconds": <number or null if not mentioned>,
  "commands": [
    {{
      "timestamp": <number, in seconds>,
      "action": "<one of the supported actions>",
      "parameters": {{...any relevant details — ALWAYS use the exact key
        "duration_seconds" for any effect's length (never "duration" or
        anything else), plus other keys as relevant like audio_file,
        direction, angle...}}
    }}
  ],
  "unmapped_instructions": ["<any instruction you couldn't confidently map>"],
  "general_instructions": "<overall notes not tied to a specific timestamp>"
}}
"""


MAX_ATTEMPTS = 3


def enhance_prompt(raw_prompt, output_filename="enhanced_prompt.json"):
    """
    Sends the user's raw prompt to Gemini and returns the structured
    command JSON, also saving it to data/specs/.

    Hardened against occasional malformed JSON from Gemini (a real issue
    seen in testing — e.g. a missing closing brace between command objects)
    with two layers:
      1. response_mime_type forces the model into strict JSON output mode.
      2. A retry loop (up to MAX_ATTEMPTS) re-calls Gemini if the response
         still isn't valid JSON, rather than failing the whole pipeline on
         one bad response.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Make sure you have a .env file in the "
            "project root containing: GEMINI_API_KEY=your_key_here"
        )

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=SYSTEM_INSTRUCTION,
        generation_config={"response_mime_type": "application/json"},
    )

    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"Sending prompt to Gemini for parsing (attempt {attempt}/{MAX_ATTEMPTS})...")
        response = model.generate_content(raw_prompt)
        raw_text = response.text.strip()

        # Safety net: strip markdown code fences if the model adds them anyway
        cleaned_text = re.sub(r"^```json\s*|\s*```$", "", raw_text, flags=re.MULTILINE).strip()

        try:
            structured_data = json.loads(cleaned_text)
            break  # success — stop retrying
        except json.JSONDecodeError as e:
            last_error = e
            print(f"⚠️  Attempt {attempt} produced invalid JSON, retrying..." if attempt < MAX_ATTEMPTS else "")
            continue
    else:
        raise ValueError(
            f"Gemini did not return valid JSON after {MAX_ATTEMPTS} attempts. "
            f"Last raw response was:\n{raw_text}"
        ) from last_error

    os.makedirs(SPECS_DIR, exist_ok=True)
    output_path = os.path.join(SPECS_DIR, output_filename)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(structured_data, f, indent=2)

    print(f"\n✅ Structured prompt saved to {output_path}")
    return structured_data


if __name__ == "__main__":
    # Test prompt — replace this with your own real example to test
    test_prompt = (
        "At around 2 seconds add a quick zoom in, then at 8 seconds cut to "
        "the next clip and add a whoosh sound right before the cut. "
        "Keep the whole thing under 45 seconds and make it feel fast and energetic."
    )
    result = enhance_prompt(test_prompt)
    print(json.dumps(result, indent=2))