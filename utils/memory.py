"""
memory.py — Conversation and report memory for the chat interface.

Stores:
  • The structured lab results (parsed JSON) for the current report
  • The full agent pipeline outputs
  • Chat history for the follow-up Q&A session

All state is kept in st.session_state so it persists across Streamlit reruns
within the same browser session but is discarded on page refresh / new session.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Session-state keys (centralised to avoid typos)
# ---------------------------------------------------------------------------

_KEY_LAB_RESULTS       = "memory_lab_results"
_KEY_PIPELINE_OUTPUT   = "memory_pipeline_output"
_KEY_CHAT_HISTORY      = "memory_chat_history"
_KEY_REPORT_PROCESSED  = "memory_report_processed"


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def init(state: Any) -> None:
    """
    Call once at the top of main.py to ensure all keys exist.
    `state` is `st.session_state`.
    """
    defaults = {
        _KEY_LAB_RESULTS:      [],
        _KEY_PIPELINE_OUTPUT:  {},
        _KEY_CHAT_HISTORY:     [],
        _KEY_REPORT_PROCESSED: False,
    }
    for key, default in defaults.items():
        if key not in state:
            state[key] = default


# ---------------------------------------------------------------------------
# Lab results (structured JSON from Extractor Agent)
# ---------------------------------------------------------------------------

def set_lab_results(state: Any, results: List[Dict]) -> None:
    state[_KEY_LAB_RESULTS] = results


def get_lab_results(state: Any) -> List[Dict]:
    return state.get(_KEY_LAB_RESULTS, [])


# ---------------------------------------------------------------------------
# Full pipeline output
# ---------------------------------------------------------------------------

def set_pipeline_output(state: Any, output: Dict) -> None:
    """
    Store the complete output dict from the multi-agent pipeline.

    Expected keys: interpretations, reasoning, safety, final_explanation
    """
    state[_KEY_PIPELINE_OUTPUT] = output
    state[_KEY_REPORT_PROCESSED] = True


def get_pipeline_output(state: Any) -> Dict:
    return state.get(_KEY_PIPELINE_OUTPUT, {})


def is_report_processed(state: Any) -> bool:
    return state.get(_KEY_REPORT_PROCESSED, False)


def clear_report(state: Any) -> None:
    """Reset all report state (e.g. when user uploads a new file)."""
    state[_KEY_LAB_RESULTS]      = []
    state[_KEY_PIPELINE_OUTPUT]  = {}
    state[_KEY_REPORT_PROCESSED] = False
    state[_KEY_CHAT_HISTORY]     = []


# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------

def add_user_message(state: Any, content: str) -> None:
    state[_KEY_CHAT_HISTORY].append({"role": "user", "content": content})


def add_assistant_message(state: Any, content: str) -> None:
    state[_KEY_CHAT_HISTORY].append({"role": "assistant", "content": content})


def get_chat_history(state: Any) -> List[Dict[str, str]]:
    return state.get(_KEY_CHAT_HISTORY, [])


def clear_chat(state: Any) -> None:
    state[_KEY_CHAT_HISTORY] = []


# ---------------------------------------------------------------------------
# Context builder for follow-up chat
# ---------------------------------------------------------------------------

def build_chat_context(state: Any) -> str:
    """
    Build a concise system-level context string to prepend to every
    follow-up chat request so the LLM is grounded in the actual report.
    """
    lab_results = get_lab_results(state)
    pipeline    = get_pipeline_output(state)

    if not lab_results:
        return ""

    lines = ["The user has uploaded a medical lab report with the following results:"]
    for r in lab_results:
        status_flag = ""
        if r.get("status") in ("low", "high"):
            status_flag = f" ⚠️ [{r['status'].upper()}]"
        lines.append(
            f"  • {r['test_name']}: {r['value']} {r.get('unit','').strip()}"
            f" (ref: {r.get('reference_range','N/A')}){status_flag}"
        )

    # Attach the safety risk level so the chat agent stays calibrated
    safety = pipeline.get("safety", {})
    risk   = safety.get("risk_level", "UNKNOWN")
    lines.append(f"\nOverall risk level assessed: {risk}")
    lines.append(
        "\nYour role: answer the user's follow-up questions about this report. "
        "Use plain, simple language. "
        "NEVER diagnose. NEVER suggest medications. "
        "Always recommend consulting a doctor for any concerns. "
        "Use uncertainty language ('may', 'can', 'possibly'). "
        "End every response with: "
        "'⚠️ This is not medical advice. For educational purposes only.'"
    )

    return "\n".join(lines)


def get_groq_messages_for_chat(state: Any, new_user_message: str) -> List[Dict[str, str]]:
    """
    Return the full messages list to send to Groq for a chat turn.
    Includes history (last N turns) plus the new message.
    """
    MAX_HISTORY_TURNS = 10  # keep context window manageable

    history = get_chat_history(state)
    # Take only the most recent turns
    recent  = history[-(MAX_HISTORY_TURNS * 2):]  # *2 because each turn = 2 messages

    messages: List[Dict[str, str]] = []
    for msg in recent:
        messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": new_user_message})
    return messages
