"""
passport_ocr_greece.py
======================
**Role**: Step 1 of 2 in the pipeline.
Sends a passport image to a Vision LLM and parses the response into a typed
`GreekPassportData` dataclass.  The validator never calls an API — it only
reads `GreekPassportData`.

Public API
----------
    ocr = GreekPassportOCR(api_key="sk-ant-...")
    data: GreekPassportData = ocr.extract_from_image("passport.jpg")
    # data is a dataclass; all fields are Optional[str]
    print(data.passport_number, data.mrz_line1)

Greek passport characteristics handled by the OCR prompt
---------------------------------------------------------
- Date format : DD MMM YY — month may be Greek (ΙΑΝ) or Latin (JAN);
                always converted to Latin in the output
- Height      : comma decimal separator, e.g. "1,82" means 1.82 m
- Bilingual   : names in both Greek (ΕΠΩΝΥΜΟ/ΟΝΟΜΑ) and Latin script
- Passport no.: 2 uppercase letters + 7 digits, e.g. "AB1234567"
- MRZ         : two lines × 44 chars; line 1 starts "P<GRC"

Porting to another AI provider
--------------------------------
All Anthropic-specific code is tagged [Migration 1/6] … [Migration 6/6].
Change only those six spots — everything else stays the same.
See README.md § "Porting to Another AI API" for a quick reference table.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

# [Migration 1/6] Replace with the target platform's SDK import.
#   OpenAI:        import openai
#   Google Gemini: import google.generativeai as genai
#   Other:         see the target platform's documentation
import anthropic


# ──────────────────────────────────────────────────────────────────────────────
# Data model
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class GreekPassportData:
    """Structured fields extracted from a Greek passport image."""

    # ── Data-page fields ────────────────────────────────────────────────────
    surname_latin: Optional[str] = None          # Surname (Latin script)
    surname_greek: Optional[str] = None          # Surname (Greek script, ΕΠΩΝΥΜΟ)
    given_names_latin: Optional[str] = None      # Given name(s) (Latin script)
    given_names_greek: Optional[str] = None      # Given name(s) (Greek script, ΟΝΟΜΑ)
    passport_number: Optional[str] = None        # Passport number (2 letters + 7 digits)
    nationality: Optional[str] = None            # Nationality as printed
    date_of_birth: Optional[str] = None          # Date of birth DD MMM YY (English month)
    sex: Optional[str] = None                    # Sex: M / F / X
    place_of_birth: Optional[str] = None         # Place of birth
    date_of_issue: Optional[str] = None          # Date of issue DD MMM YY
    date_of_expiry: Optional[str] = None         # Date of expiry DD MMM YY
    height: Optional[str] = None                 # Height with comma decimal, e.g. "1,82"
    personal_number: Optional[str] = None        # Personal/ID number (ΑΡΙΘ. ΤΑΥΤΟΤΗΤΑΣ)
    issuing_authority: Optional[str] = None      # Issuing authority

    # ── MRZ ─────────────────────────────────────────────────────────────────
    mrz_line1: Optional[str] = None              # MRZ line 1 (44 chars, starts P<GRC…)
    mrz_line2: Optional[str] = None              # MRZ line 2 (44 chars)

    # ── Extraction notes ─────────────────────────────────────────────────────
    extraction_notes: Optional[str] = None       # Image quality, uncertain fields, etc.


# ──────────────────────────────────────────────────────────────────────────────
# OCR system prompt (stable portion — used with prompt caching)
# ──────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a specialist in reading and transcribing Greek biometric passports (ΔΙΑΒΑΤΗΡΙΟ).
Your task is to extract every visible field from a Greek passport data page and return
the information as a single valid JSON object — nothing else.

## Greek Passport Characteristics You MUST Handle

### 1. Date Format
Greek passports print dates as DD MMM YY, where MMM is a 3–4 letter month abbreviation.
The month may appear in **Greek** or **Latin** (English) characters:

| Greek abbr | Latin abbr | Month     |
|-----------|-----------|-----------|
| ΙΑΝ       | JAN       | January   |
| ΦΕΒ       | FEB       | February  |
| ΜΑΡ       | MAR       | March     |
| ΑΠΡ       | APR       | April     |
| ΜΑΙ       | MAY       | May       |
| ΙΟΥΝ      | JUN       | June      |
| ΙΟΥΛ      | JUL       | July      |
| ΑΥΓ       | AUG       | August    |
| ΣΕΠ       | SEP       | September |
| ΟΚΤ       | OCT       | October   |
| ΝΟΕ       | NOV       | November  |
| ΔΕΚ       | DEC       | December  |

**Always convert Greek month abbreviations to their English equivalents in your output.**
Example: "14 ΜΑΡ 73" → output "14 MAR 73".

### 2. Height
Height uses a **comma as the decimal separator** (European style):
- "1,82" means 1.82 metres.
Preserve the comma — do NOT convert to a period.

### 3. Bilingual Fields
Names appear in both Greek script (ΕΠΩΝΥΜΟ / ΟΝΟΜΑ) and Latin script.
Capture both versions separately.

### 4. Passport Number Format
Two uppercase Latin letters followed by exactly seven digits: e.g. "AB1234567", "ΑΒ1234567".
Note that Greek letters Α/Β may appear; convert them to Latin A/B.

### 5. MRZ (Machine Readable Zone)
Two lines of exactly 44 characters each at the bottom of the data page:
- Line 1 starts with "P<GRC".
- The filler character is "<" (less-than sign).
Transcribe the MRZ **exactly** — every "<", every digit, every letter.

## Output Format
Return ONLY a single JSON object with **exactly** these keys.
Use null for any field that is not visible or not present.

{
    "surname_latin":       "LAST NAME in Latin script",
    "surname_greek":       "ΕΠΩΝΥΜΟ in Greek script",
    "given_names_latin":   "GIVEN NAME(S) in Latin script",
    "given_names_greek":   "ΟΝΟΜΑ in Greek script",
    "passport_number":     "2 uppercase letters + 7 digits, e.g. AB1234567",
    "nationality":         "nationality as printed, e.g. HELLENIC or ΕΛΛΗΝΙΚΗ",
    "date_of_birth":       "DD MMM YY in English, e.g. 14 MAR 73",
    "sex":                 "M, F, or X",
    "place_of_birth":      "place of birth as printed",
    "date_of_issue":       "DD MMM YY in English",
    "date_of_expiry":      "DD MMM YY in English",
    "height":              "height with comma decimal, e.g. 1,82",
    "personal_number":     "personal/ID number if present, else null",
    "issuing_authority":   "issuing authority as printed",
    "mrz_line1":           "full 44-character MRZ line 1 starting with P<GRC",
    "mrz_line2":           "full 44-character MRZ line 2",
    "extraction_notes":    "any observations about quality, partial visibility, or uncertainty"
}

Do NOT wrap the JSON in markdown code fences. Output raw JSON only.
"""


# ──────────────────────────────────────────────────────────────────────────────
# OCR class
# ──────────────────────────────────────────────────────────────────────────────

class GreekPassportOCR:
    """
    Extracts structured passport data from an image using the Claude Vision API.

    Features:
    - System prompt uses prompt caching (stable content written to cache once)
    - Streaming to avoid HTTP timeouts on large images
    - Supports JPEG, PNG, GIF, and WebP formats
    """

    # Supported image formats
    _MEDIA_TYPE_MAP: dict[str, str] = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }

    def __init__(self, api_key: Optional[str] = None) -> None:
        # [Migration 2/6] Replace with the target platform's client initialisation.
        #   OpenAI:        self._client = openai.OpenAI(api_key=...)
        #   Google Gemini: genai.configure(api_key=...)
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

        # [Migration 3/6] Replace with the target platform's vision-capable model name.
        #   OpenAI:        "gpt-4o"
        #   Google Gemini: "gemini-1.5-pro"
        self._model = "claude-opus-4-7"

    # ── Public interface ─────────────────────────────────────────────────────

    def extract_from_image(self, image_path: str | Path) -> GreekPassportData:
        """
        Extract structured fields from a passport image file.

        Args:
            image_path: Path to the passport image (JPG / PNG / GIF / WebP).

        Returns:
            GreekPassportData instance with all extractable fields populated.

        Raises:
            FileNotFoundError: Image file does not exist.
            ValueError: API response cannot be parsed as JSON.
            anthropic.APIError: API call failed.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        image_data, media_type = self._encode_image(image_path)
        raw_json = self._call_vision_api(image_data, media_type)
        return self._parse_response(raw_json)

    def to_dict(self, data: GreekPassportData) -> dict:
        """Convert a GreekPassportData instance to a plain dictionary."""
        return asdict(data)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _encode_image(self, path: Path) -> tuple[str, str]:
        """Read the image file and return (base64_string, mime_type)."""
        suffix = path.suffix.lower()
        media_type = self._MEDIA_TYPE_MAP.get(suffix)
        if media_type is None:
            raise ValueError(
                f"Unsupported image format '{suffix}'. "
                f"Supported: {', '.join(self._MEDIA_TYPE_MAP.keys())}"
            )
        with open(path, "rb") as f:
            encoded = base64.standard_b64encode(f.read()).decode("utf-8")
        return encoded, media_type

    def _call_vision_api(self, image_data: str, media_type: str) -> str:
        """
        Call the Claude Vision API and return the raw text response.

        - System prompt is sent with cache_control (stable content cached)
        - Streaming is used to avoid HTTP timeouts on large images
        """
        # [Migration 4/6] Replace this entire block with the target platform's API call.
        # This is where most migration effort is concentrated.
        #
        # The block below uses the Anthropic SDK (streaming + prompt caching).
        # When migrating, rewrite to match the target platform's conventions:
        #   a. Pass _SYSTEM_PROMPT as the system prompt
        #   b. Include the base64 image (media_type + image_data) in the user message
        #   c. Return the model's raw text output for _parse_response()
        #
        # ── OpenAI reference implementation ─────────────────────────────────
        # response = self._client.chat.completions.create(
        #     model=self._model,
        #     max_tokens=2048,
        #     messages=[
        #         {"role": "system", "content": _SYSTEM_PROMPT},
        #         {"role": "user", "content": [
        #             {"type": "image_url", "image_url": {
        #                 "url": f"data:{media_type};base64,{image_data}"}},
        #             {"type": "text", "text": "Please extract all fields..."},
        #         ]},
        #     ],
        # )
        # return response.choices[0].message.content
        # ────────────────────────────────────────────────────────────────────

        # [Migration 5/6] cache_control is Anthropic-specific (prompt caching).
        # Remove this field when migrating to another platform — the system prompt
        # will still be sent correctly, just without caching.
        with self._client.messages.stream(
            model=self._model,
            max_tokens=2048,
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},  # Anthropic prompt caching — remove when migrating
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,  # e.g. "image/jpeg"
                                "data": image_data,        # base64-encoded string
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                "Please extract all fields from this Greek passport image "
                                "and return them as the JSON object specified in your instructions."
                            ),
                        },
                    ],
                }
            ],
        ) as stream:
            message = stream.get_final_message()

        # [Migration 6/6] Extract text content from the response object.
        # Response structure differs by platform — adjust for the target:
        #   OpenAI:        response.choices[0].message.content
        #   Google Gemini: response.text
        for block in message.content:
            if block.type == "text":
                return block.text

        raise ValueError("No text content block found in the API response.")

    def _parse_response(self, response_text: str) -> GreekPassportData:
        """Parse the model's JSON response into a GreekPassportData instance."""
        text = response_text.strip()

        # Strip markdown code fences if the model wraps the JSON
        if text.startswith("```"):
            lines = text.split("\n")
            inner_lines = []
            in_block = False
            for line in lines:
                if line.startswith("```") and not in_block:
                    in_block = True
                    continue
                if line.startswith("```") and in_block:
                    break
                if in_block:
                    inner_lines.append(line)
            text = "\n".join(inner_lines).strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse API response as JSON: {exc}\n"
                f"Raw response (first 500 chars): {response_text[:500]}"
            ) from exc

        return GreekPassportData(
            surname_latin=data.get("surname_latin"),
            surname_greek=data.get("surname_greek"),
            given_names_latin=data.get("given_names_latin"),
            given_names_greek=data.get("given_names_greek"),
            passport_number=data.get("passport_number"),
            nationality=data.get("nationality"),
            date_of_birth=data.get("date_of_birth"),
            sex=data.get("sex"),
            place_of_birth=data.get("place_of_birth"),
            date_of_issue=data.get("date_of_issue"),
            date_of_expiry=data.get("date_of_expiry"),
            height=data.get("height"),
            personal_number=data.get("personal_number"),
            issuing_authority=data.get("issuing_authority"),
            mrz_line1=data.get("mrz_line1"),
            mrz_line2=data.get("mrz_line2"),
            extraction_notes=data.get("extraction_notes"),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Quick-test entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python passport_ocr_greece.py <image_path>")
        sys.exit(1)

    ocr = GreekPassportOCR()
    result = ocr.extract_from_image(sys.argv[1])
    print(json.dumps(ocr.to_dict(result), ensure_ascii=False, indent=2))
