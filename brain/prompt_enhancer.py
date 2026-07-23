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

KNOWN LIMITATION (documented, not hidden):
Gemini occasionally returns malformed JSON (e.g. a missing closing brace on
a nested object) even when asked for JSON-only output. Two mitigations are
applied: (1) response_mime_type="application/json" is set on the generation
config, which puts the model into a stricter JSON-output mode and reduces
(but does not eliminate) malformed responses; (2) the generate+parse step is
retried up to MAX_ATTEMPTS times before giving up. If all attempts fail, the
original ValueError behavior (raising with the last raw response attached)
is preserved — nothing is silently guessed or repaired.
"""

import os
import json
import re
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

SPECS_DIR = os.path.join("data", "specs")
MAX_ATTEMPTS = 3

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

Required JSON output format:
{{
  "target_duration_seconds": <number or null if not mentioned>,
  "commands": [
    {{
      "timestamp": <number, in seconds>,
      "action": "<one of the supported actions>",
      "parameters": {{...any relevant details, e.g. duration, audio_file, direction...}}
    }}
  ],
  "unmapped_instructions": ["<any instruction you couldn't confidently map>"],
  "general_instructions": "<overall notes not tied to a specific timestamp>"
}}
"""


def enhance_prompt(raw_prompt, output_filename="enhanced_prompt.json"):
    """
    Sends the user's raw prompt to Gemini and returns the structured
    command JSON, also saving it to data/specs/.

    Retries the generate+parse step up to MAX_ATTEMPTS times if Gemini
    returns invalid JSON, since this is a known occasional flake in Gemini's
    output (see module docstring). Only raises after all attempts fail.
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

    last_raw_text = None
    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"Sending prompt to Gemini for parsing (attempt {attempt}/{MAX_ATTEMPTS})...")
        response = model.generate_content(raw_prompt)
        raw_text = response.text.strip()
        last_raw_text = raw_text

        # Safety net: strip markdown code fences if the model adds them anyway
        cleaned_text = re.sub(r"^```json\s*|\s*```$", "", raw_text, flags=re.MULTILINE).strip()

        try:
            structured_data = json.loads(cleaned_text)
            break
        except json.JSONDecodeError as e:
            last_error = e
            print(f"⚠️  Attempt {attempt} returned invalid JSON, "
                  f"{'retrying' if attempt < MAX_ATTEMPTS else 'giving up'}...")
    else:
        raise ValueError(
            f"Gemini did not return valid JSON after {MAX_ATTEMPTS} attempts. "
            f"Last raw response was:\n{last_raw_text}"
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
        "Also remove any awkward silences or dead air throughout. "
        "Keep the whole thing under 45 seconds and make it feel fast and energetic."
)
    
    result = enhance_prompt(test_prompt)
    print(json.dumps(result, indent=2))