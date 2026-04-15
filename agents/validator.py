"""
validator.py — Validator / Critic Agent + Safety Layer

Responsibilities
----------------
Validator / Critic Agent:
  • Review the Reasoner's output for overconfidence or diagnostic statements.
  • Rewrite any unsafe language.
  • Flag and remove hallucinated medical claims.

Safety Layer:
  • Assign a risk level: LOW / MEDIUM / HIGH (based on number & severity of
    abnormal results and confidence score from Reasoner).
  • Generate final, safe patient-facing text.
  • Append the mandatory disclaimer to every output.

The two roles are implemented as separate methods on a single class to keep
them co-located (they share the same LLM call for efficiency).
"""

import json
import logging
from typing import Dict, List

from utils.groq_client import GroqClientPool
from utils.parser import parse_json_response, validate_safety, ParseError

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "\n\n---\n"
    "⚠️ **Disclaimer:** This is NOT medical advice. "
    "The information above is for educational purposes only. "
    "Always consult a qualified healthcare professional for diagnosis, "
    "treatment, or any medical decisions."
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a medical safety officer and critic.
Your job is to:
1. Review the reasoning summary for ANY diagnostic claims, overconfidence,
   or hallucinated medical statements.
2. Rewrite the explanation to be safe, humble, and cautious.
3. Assign a risk_level based on the overall picture:
   - LOW    : all results normal OR minor deviations, no urgent concern
   - MEDIUM : some abnormal values that need monitoring
   - HIGH   : significantly abnormal values; consultation strongly advised
4. Provide what_to_do advice:
   - LOW    : "Your results appear largely normal. Continue healthy habits
               and attend routine check-ups."
   - MEDIUM : "Some values are outside the normal range. Monitor them and
               discuss with your doctor at your next visit."
   - HIGH   : "Several values are significantly outside normal ranges.
               Please consult a doctor soon for a proper evaluation."
5. Produce a safe, rewritten explanation and a simple (ELI5) version.
6. NEVER add a diagnosis. NEVER suggest medication.
7. Output a single JSON object with keys:
   "risk_level"              : "LOW" | "MEDIUM" | "HIGH"
   "what_to_do"              : action advice string
   "safe_explanation"        : rewritten adult-level safe explanation
   "simple_safe_explanation" : rewritten ELI5 safe explanation
8. Output ONLY the JSON object — no markdown, no preamble.
"""

_USER_TEMPLATE = """Please review and make safe the following medical reasoning output.

Lab Results Summary:
{lab_summary}

Reasoner Summary:
{reasoner_summary}

Reasoner Patterns:
{patterns_json}

Confidence Score from Reasoner: {confidence_score}/100
Number of Abnormal Results: {abnormal_count}

Return a single JSON object as specified.
"""

# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class ValidatorAgent:
    """
    Combined Validator / Critic + Safety Layer.
    """

    def __init__(self, client_pool: GroqClientPool, model: str = "llama3-70b-8192"):
        self._pool  = client_pool
        self._model = model

    def run(
        self,
        lab_results: List[Dict],
        reasoning: Dict,
    ) -> Dict:
        """
        Parameters
        ----------
        lab_results : structured lab results from ExtractorAgent
        reasoning   : output of ReasonerAgent.run()

        Returns
        -------
        Validated safety dict with risk_level, what_to_do,
        safe_explanation, simple_safe_explanation.
        The DISCLAIMER is appended to the text fields automatically.
        """
        # Build a compact lab summary for the prompt
        abnormal_count = sum(
            1 for r in lab_results if r.get("status") in ("low", "high")
        )

        lab_lines = []
        for r in lab_results:
            flag = f" [{r['status'].upper()}]" if r.get("status") in ("low","high") else ""
            lab_lines.append(
                f"{r['test_name']}: {r['value']} {r.get('unit','')} "
                f"(ref {r.get('reference_range','N/A')}){flag}"
            )

        user_message = _USER_TEMPLATE.format(
            lab_summary="\n".join(lab_lines),
            reasoner_summary=reasoning.get("summary", ""),
            patterns_json=json.dumps(reasoning.get("patterns", []), indent=2),
            confidence_score=reasoning.get("confidence_score", 0),
            abnormal_count=abnormal_count,
        )

        last_error = None
        for attempt in range(2):
            try:
                raw = self._pool.chat(
                    messages=[{"role": "user", "content": user_message}],
                    system=_SYSTEM_PROMPT,
                    model=self._model,
                    max_tokens=2048,
                    temperature=0.2,
                )
                parsed = parse_json_response(raw)
                result = validate_safety(parsed)

                # Append disclaimer to all text fields
                result["safe_explanation"]        += DISCLAIMER
                result["simple_safe_explanation"] += DISCLAIMER

                logger.info("Validator risk_level=%s", result["risk_level"])
                return result

            except ParseError as exc:
                last_error = exc
                logger.warning("Validator attempt %d error: %s", attempt + 1, exc)
                user_message += "\n\nIMPORTANT: Return ONLY a valid JSON object."

        raise RuntimeError(
            f"Validator Agent failed after 2 attempts. Last error: {last_error}"
        )

    @staticmethod
    def apply_heuristic_risk(lab_results: List[Dict], reasoning: Dict) -> str:
        """
        Rule-based heuristic risk level as a fallback (no LLM call needed).
        Used if the Validator LLM call fails entirely.
        """
        abnormal = [r for r in lab_results if r.get("status") in ("low", "high")]
        score    = reasoning.get("confidence_score", 0)

        if not abnormal and score < 30:
            return "LOW"
        if len(abnormal) >= 3 or score >= 70:
            return "HIGH"
        return "MEDIUM"
