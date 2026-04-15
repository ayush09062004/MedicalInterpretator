"""
reasoner.py — Reasoning Agent

Responsibility
--------------
Look at ALL lab results together and identify possible patterns or
associations between the abnormal values.

Key constraints:
  • Use ONLY cautious language: "may suggest", "can be associated with",
    "possibly", "sometimes seen together in".
  • NEVER give a definitive diagnosis.
  • NEVER name a specific disease as a certainty.
  • NEVER suggest medication.
  • Assign a confidence_score (0–100) reflecting how clear the pattern is.
  • Produce both a normal-language summary and a simple (ELI5) summary.
"""

import json
import logging
from typing import List, Dict

from utils.groq_client import GroqClientPool
from utils.parser import parse_json_response, validate_reasoning, ParseError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a cautious, board-certified physician reviewing
a patient's lab results to identify notable patterns.

Strict rules:
1. Look at all results together to find patterns among abnormal values.
2. Use ONLY uncertain language:
   "may suggest", "can be associated with", "sometimes seen in",
   "could possibly indicate", "may warrant further investigation".
3. NEVER diagnose. NEVER say "you have X disease".
4. NEVER recommend a specific medication or treatment.
5. If multiple abnormal values together might form a recognisable pattern,
   you may note it cautiously (e.g. "low iron and low haemoglobin may be
   associated with iron-deficiency anaemia — please consult a doctor").
6. Include a confidence_score (integer 0–100):
   0–30  = insufficient data / normal results
   31–60 = mild concern, worth monitoring
   61–80 = moderate concern
   81–100= significant concern (still NOT a diagnosis)
7. Output a single JSON object with keys:
   "patterns"          : list of cautious pattern strings (may be empty list)
   "confidence_score"  : integer 0–100
   "summary"           : paragraph for adult patient (cautious language)
   "simple_summary"    : same thing for a 10-year-old
8. Output ONLY the JSON object — no markdown, no preamble.
"""

_USER_TEMPLATE = """Review the following lab results and identify any patterns.
Return a single JSON object as specified.

All Lab Results:
{all_results_json}

Interpretations from Medical Interpreter:
{interpretations_json}
"""

# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class ReasonerAgent:
    """
    Reasoning Agent — identifies cross-parameter patterns with cautious language.
    """

    def __init__(self, client_pool: GroqClientPool, model: str = "llama3-70b-8192"):
        self._pool  = client_pool
        self._model = model

    def run(
        self,
        lab_results: List[Dict],
        interpretations: List[Dict],
    ) -> Dict:
        """
        Parameters
        ----------
        lab_results      : output of ExtractorAgent.run()
        interpretations  : output of InterpreterAgent.run()

        Returns
        -------
        Validated reasoning dict with patterns, confidence_score, summary,
        simple_summary.
        """
        if not lab_results:
            raise ValueError("No lab results to reason about.")

        # Filter to abnormal results to focus the LLM's attention
        abnormal = [r for r in lab_results if r.get("status") in ("low", "high")]

        all_json  = json.dumps(lab_results, indent=2)
        interp_json = json.dumps(interpretations, indent=2)

        # If nothing is abnormal, keep summary short
        if not abnormal:
            user_message = (
                "All lab results appear to be within normal ranges. "
                "Please produce a brief reassuring JSON summary.\n\n"
                + _USER_TEMPLATE.format(
                    all_results_json=all_json,
                    interpretations_json=interp_json,
                )
            )
        else:
            user_message = _USER_TEMPLATE.format(
                all_results_json=all_json,
                interpretations_json=interp_json,
            )

        last_error = None
        for attempt in range(2):
            try:
                raw = self._pool.chat(
                    messages=[{"role": "user", "content": user_message}],
                    system=_SYSTEM_PROMPT,
                    model=self._model,
                    max_tokens=2048,
                    temperature=0.4,
                )
                parsed  = parse_json_response(raw)
                result  = validate_reasoning(parsed)
                logger.info(
                    "Reasoner confidence=%d, patterns=%d",
                    result["confidence_score"],
                    len(result["patterns"]),
                )
                return result

            except ParseError as exc:
                last_error = exc
                logger.warning("Reasoner attempt %d error: %s", attempt + 1, exc)
                user_message += "\n\nIMPORTANT: Return ONLY a valid JSON object."

        raise RuntimeError(
            f"Reasoner Agent failed after 2 attempts. Last error: {last_error}"
        )
