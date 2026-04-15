"""
interpreter.py — Medical Interpreter Agent

Responsibility
--------------
Take the structured list of lab results from the Extractor Agent and produce
a plain-language explanation for each one — in two styles:

  plain_explanation : suitable for an adult with no medical background
  simple_explanation: "Explain Like I'm 10" (ELI5) — for the toggle feature

Strict rules applied in the prompt:
  • Explain what the test measures.
  • State whether the value is normal / low / high.
  • Do NOT infer relationships between tests.
  • Do NOT diagnose any condition.
  • Do NOT suggest medications.
  • Use uncertainty language where relevant ("can be associated with").
"""

import json
import logging
from typing import List, Dict

from utils.groq_client import GroqClientPool
from utils.parser import parse_json_response, validate_interpretation, ParseError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a friendly medical educator who explains lab results
in plain language for patients.

Critical rules — violations are not allowed:
1. Explain what each test MEASURES (e.g. "Haemoglobin measures the oxygen-carrying
   protein in your red blood cells").
2. State whether the result is within, below, or above the reference range.
3. Provide a brief note on what a low/high/normal value generally indicates
   using cautious language: "may", "can be associated with", "sometimes seen in".
4. NEVER say "you have [disease]" or "this means you have [condition]".
5. NEVER suggest any medication or treatment.
6. NEVER draw conclusions from combinations of tests — interpret each independently.
7. Output a JSON array where each element has:
   "test_name", "plain_explanation", "simple_explanation"
   "simple_explanation" should be phrased for a 10-year-old child.
8. Output ONLY the JSON array — no markdown, no preamble.
"""

_USER_TEMPLATE = """Here are the lab results to explain. 
Return a JSON array with plain_explanation and simple_explanation for each.

Lab Results:
{results_json}
"""

# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class InterpreterAgent:
    """
    Medical Interpreter Agent — produces plain + ELI5 explanations per test.
    """

    def __init__(self, client_pool: GroqClientPool, model: str = "llama3-70b-8192"):
        self._pool  = client_pool
        self._model = model

    def run(self, lab_results: List[Dict]) -> List[Dict]:
        """
        Parameters
        ----------
        lab_results : output of ExtractorAgent.run()

        Returns
        -------
        List of interpretation dicts with test_name, plain_explanation,
        simple_explanation.
        """
        if not lab_results:
            raise ValueError("No lab results to interpret.")

        # Provide a compact representation to keep tokens manageable
        compact = [
            {
                "test_name": r["test_name"],
                "value":     r["value"],
                "unit":      r["unit"],
                "reference_range": r["reference_range"],
                "status":    r["status"],
            }
            for r in lab_results
        ]

        user_message = _USER_TEMPLATE.format(
            results_json=json.dumps(compact, indent=2)
        )

        last_error = None
        for attempt in range(2):
            try:
                raw = self._pool.chat(
                    messages=[{"role": "user", "content": user_message}],
                    system=_SYSTEM_PROMPT,
                    model=self._model,
                    max_tokens=3000,
                    temperature=0.3,
                )
                parsed  = parse_json_response(raw)
                results = validate_interpretation(parsed)
                logger.info("Interpreter produced %d interpretations.", len(results))
                return results

            except ParseError as exc:
                last_error = exc
                logger.warning("Interpreter attempt %d error: %s", attempt + 1, exc)
                user_message += (
                    "\n\nIMPORTANT: Return ONLY a valid JSON array, no extra text."
                )

        raise RuntimeError(
            f"Interpreter Agent failed after 2 attempts. Last error: {last_error}"
        )
