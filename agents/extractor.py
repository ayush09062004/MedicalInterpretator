"""
extractor.py — Extractor Agent

Responsibility
--------------
Convert raw OCR / pasted text from a medical report into a structured JSON
list of lab result objects.

Each object has:
  test_name       : str   — canonical name of the test
  value           : str   — measured value (kept as string to preserve units)
  unit            : str   — unit of measurement (e.g. mg/dL, g/dL)
  reference_range : str   — lab's reference range (e.g. "70–100")
  status          : str   — "low" | "normal" | "high" | "unknown"

The agent does NOT interpret values; that is the Interpreter Agent's job.
"""

import logging
from typing import List, Dict

from utils.groq_client import GroqClientPool
from utils.parser import parse_json_response, validate_lab_results, ParseError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a precise medical data extraction specialist.
Your ONLY job is to convert raw medical lab report text into structured JSON.

Rules:
1. Extract EVERY lab test / parameter you can identify.
2. Output a JSON array.  Each element must have EXACTLY these keys:
   "test_name", "value", "unit", "reference_range", "status"
3. "status" must be one of: "low", "normal", "high", "unknown"
   Determine status by comparing value to reference_range.
   If reference_range is missing, use "unknown".
4. Keep values exactly as they appear (e.g. "12.5", "Negative", "3+").
5. Do NOT add explanations, commentary, or extra keys.
6. Output ONLY the JSON array — no markdown fences, no preamble.

Example output:
[
  {"test_name": "Haemoglobin", "value": "10.2", "unit": "g/dL",
   "reference_range": "12.0–16.0", "status": "low"},
  {"test_name": "Fasting Blood Sugar", "value": "98", "unit": "mg/dL",
   "reference_range": "70–100", "status": "normal"}
]
"""

_USER_TEMPLATE = """Extract all lab results from the following medical report text.
Return ONLY a JSON array as specified.

--- REPORT TEXT START ---
{ocr_text}
--- REPORT TEXT END ---
"""


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class ExtractorAgent:
    """
    Extractor Agent — turns raw text into structured lab result JSON.
    """

    def __init__(self, client_pool: GroqClientPool, model: str = "llama3-70b-8192"):
        self._pool  = client_pool
        self._model = model

    def run(self, ocr_text: str) -> List[Dict]:
        """
        Parameters
        ----------
        ocr_text : raw text from OCR / user paste

        Returns
        -------
        List of validated lab-result dicts.
        Raises RuntimeError if the LLM cannot produce parseable output after retries.
        """
        if not ocr_text.strip():
            raise ValueError("OCR text is empty — nothing to extract.")

        user_message = _USER_TEMPLATE.format(ocr_text=ocr_text[:8000])  # cap context

        # Try up to 2 times in case of malformed JSON
        last_error = None
        for attempt in range(2):
            try:
                raw_response = self._pool.chat(
                    messages=[{"role": "user", "content": user_message}],
                    system=_SYSTEM_PROMPT,
                    model=self._model,
                    max_tokens=2048,
                    temperature=0.1,  # low temp = more deterministic JSON
                )
                parsed  = parse_json_response(raw_response)
                results = validate_lab_results(parsed)
                logger.info("Extractor produced %d lab results.", len(results))
                return results

            except ParseError as exc:
                last_error = exc
                logger.warning("Extractor attempt %d parse error: %s", attempt + 1, exc)
                # On second attempt, add explicit nudge to the prompt
                user_message = (
                    user_message
                    + "\n\nIMPORTANT: Your previous response could not be parsed. "
                    "Return ONLY a valid JSON array, nothing else."
                )

        raise RuntimeError(
            f"Extractor Agent failed to produce valid JSON after 2 attempts.\n"
            f"Last error: {last_error}"
        )
