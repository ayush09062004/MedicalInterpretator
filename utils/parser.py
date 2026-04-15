"""
parser.py — Safely parse and validate structured data returned by LLM agents.

The LLM is asked to return JSON; this module:
  1. Strips markdown code-fences if the model wraps output in ```json … ```.
  2. Parses the JSON.
  3. Validates the expected schema.
  4. Returns a clean Python dict or raises ParseError with a helpful message.
"""

import json
import re
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ParseError(ValueError):
    """Raised when LLM output cannot be parsed into the expected structure."""


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def parse_json_response(raw: str) -> Any:
    """
    Strip markdown fences and parse JSON from an LLM response.

    Returns the parsed Python object (dict or list).
    Raises ParseError on failure.
    """
    cleaned = _strip_fences(raw)

    # Sometimes models include trailing commas — attempt a lenient parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to salvage by extracting the first JSON object/array in the string
        salvaged = _extract_first_json(cleaned)
        if salvaged is not None:
            return salvaged
        raise ParseError(
            f"Could not parse JSON from LLM response.\n"
            f"Raw output (first 500 chars):\n{raw[:500]}"
        )


def validate_lab_results(data: Any) -> List[Dict]:
    """
    Validate that parsed JSON matches the expected lab-result schema.

    Expected schema (list of objects):
    [
      {
        "test_name": str,
        "value": str | float,
        "unit": str,            # optional
        "reference_range": str, # optional
        "status": "low" | "normal" | "high" | "unknown"
      },
      ...
    ]

    Returns the validated list (with defaults filled in).
    Raises ParseError if the structure is fundamentally wrong.
    """
    if isinstance(data, dict):
        # Model may have wrapped the list in {"results": [...]}
        for key in ("results", "tests", "lab_results", "parameters", "items"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break
        else:
            # Single-item dict — try to interpret as one result
            data = [data]

    if not isinstance(data, list):
        raise ParseError(
            f"Expected a JSON list of lab results, got {type(data).__name__}."
        )

    validated = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            logger.warning("Skipping non-dict item at index %d: %s", i, item)
            continue

        result = {
            "test_name": str(item.get("test_name", item.get("name", f"Test {i+1}"))).strip(),
            "value": item.get("value", "N/A"),
            "unit": str(item.get("unit", "")).strip(),
            "reference_range": str(item.get("reference_range", item.get("range", "N/A"))).strip(),
            "status": _normalise_status(item.get("status", "unknown")),
        }
        validated.append(result)

    if not validated:
        raise ParseError("No valid lab result entries found in LLM output.")

    return validated


def validate_interpretation(data: Any) -> List[Dict]:
    """
    Validate the Medical Interpreter Agent output.

    Expected schema:
    [
      {
        "test_name": str,
        "plain_explanation": str,
        "simple_explanation": str   # 'explain like I'm 10' version
      },
      ...
    ]
    """
    if isinstance(data, dict):
        for key in ("interpretations", "results", "explanations"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break
        else:
            data = [data]

    validated = []
    for item in data:
        if not isinstance(item, dict):
            continue
        validated.append({
            "test_name": str(item.get("test_name", "Unknown")).strip(),
            "plain_explanation": str(item.get("plain_explanation", item.get("explanation", ""))).strip(),
            "simple_explanation": str(item.get("simple_explanation", item.get("eli5", ""))).strip(),
        })
    return validated


def validate_reasoning(data: Any) -> Dict:
    """
    Validate Reasoning Agent output.

    Expected schema:
    {
      "patterns": [str, ...],
      "confidence_score": 0–100,
      "summary": str,
      "simple_summary": str
    }
    """
    if not isinstance(data, dict):
        raise ParseError(f"Reasoning output should be a dict, got {type(data).__name__}.")

    return {
        "patterns": [str(p) for p in data.get("patterns", [])],
        "confidence_score": _clamp(data.get("confidence_score", 50), 0, 100),
        "summary": str(data.get("summary", "")).strip(),
        "simple_summary": str(data.get("simple_summary", data.get("summary", ""))).strip(),
    }


def validate_safety(data: Any) -> Dict:
    """
    Validate Safety Layer output.

    Expected schema:
    {
      "risk_level": "LOW" | "MEDIUM" | "HIGH",
      "what_to_do": str,
      "safe_explanation": str,
      "simple_safe_explanation": str
    }
    """
    if not isinstance(data, dict):
        raise ParseError(f"Safety output should be a dict, got {type(data).__name__}.")

    risk = str(data.get("risk_level", "MEDIUM")).upper().strip()
    if risk not in {"LOW", "MEDIUM", "HIGH"}:
        risk = "MEDIUM"

    return {
        "risk_level": risk,
        "what_to_do": str(data.get("what_to_do", "Please consult your healthcare provider.")).strip(),
        "safe_explanation": str(data.get("safe_explanation", data.get("explanation", ""))).strip(),
        "simple_safe_explanation": str(
            data.get("simple_safe_explanation", data.get("simple_explanation", ""))
        ).strip(),
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _strip_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` markdown code fences."""
    # Remove opening fence (with optional language tag)
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text.strip())
    # Remove closing fence
    text = re.sub(r"\s*```$", "", text.strip())
    return text.strip()


def _extract_first_json(text: str) -> Optional[Any]:
    """
    Try to locate and parse the first complete JSON object or array
    within an arbitrary string.
    """
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = text.find(start_char)
        if start == -1:
            continue
        # Walk forward to find the matching close bracket
        depth = 0
        for i, ch in enumerate(text[start:], start=start):
            if ch == start_char:
                depth += 1
            elif ch == end_char:
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break  # try next bracket type
    return None


def _normalise_status(raw: Any) -> str:
    raw = str(raw).strip().lower()
    if raw in {"low", "below normal", "below", "decreased", "deficient"}:
        return "low"
    if raw in {"high", "above normal", "above", "elevated", "increased", "abnormal"}:
        return "high"
    if raw in {"normal", "within range", "within normal limits", "wnl", "ok"}:
        return "normal"
    return "unknown"


def _clamp(value: Any, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return (lo + hi) // 2
