"""
main.py — "Explain My Medical Report" — Safe Multi-Agent System
================================================================

Streamlit entry-point.  Run with:
    streamlit run main.py

Architecture:
  User Upload → OCR → ExtractorAgent → InterpreterAgent
              → ReasonerAgent → ValidatorAgent → Streamlit UI
              ↓
         Chat Interface (memory-backed follow-up Q&A)
"""

import logging
import traceback
from typing import List, Dict, Optional

import streamlit as st

# --- Internal modules -------------------------------------------------------
from utils.groq_client import GroqClientPool
from utils.ocr         import extract_text
from utils import memory as mem
from agents.extractor  import ExtractorAgent
from agents.interpreter import InterpreterAgent
from agents.reasoner   import ReasonerAgent
from agents.validator  import ValidatorAgent, DISCLAIMER

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Explain My Medical Report",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ── Typography ── */
    .main-title   { font-size: 2.2rem; font-weight: 700; color: #1a5276; }
    .sub-title    { font-size: 1.05rem; color: #555; margin-top: -0.5rem; }

    /* ── Status badges ── */
    .badge-high   { background:#c0392b; color:#fff; padding:2px 8px;
                    border-radius:12px; font-size:0.8rem; font-weight:600; }
    .badge-low    { background:#1a5276; color:#fff; padding:2px 8px;
                    border-radius:12px; font-size:0.8rem; font-weight:600; }
    .badge-normal { background:#1e8449; color:#fff; padding:2px 8px;
                    border-radius:12px; font-size:0.8rem; font-weight:600; }
    .badge-unknown{ background:#7f8c8d; color:#fff; padding:2px 8px;
                    border-radius:12px; font-size:0.8rem; font-weight:600; }

    /* ── Risk level cards ── */
    .risk-low     { background:#d5f5e3; border-left:5px solid #27ae60;
                    padding:12px 16px; border-radius:6px; margin:8px 0; }
    .risk-medium  { background:#fef9e7; border-left:5px solid #f39c12;
                    padding:12px 16px; border-radius:6px; margin:8px 0; }
    .risk-high    { background:#fdedec; border-left:5px solid #e74c3c;
                    padding:12px 16px; border-radius:6px; margin:8px 0; }

    /* ── Disclaimer box ── */
    .disclaimer   { background:#fdfefe; border:1px solid #abebc6;
                    border-left:5px solid #27ae60; padding:10px 14px;
                    border-radius:6px; font-size:0.85rem; color:#1a5276; }

    /* ── Chat bubbles ── */
    .chat-user    { background:#eaf4fb; border-radius:10px 10px 2px 10px;
                    padding:10px 14px; margin:4px 0; }
    .chat-bot     { background:#f9f9f9; border-radius:10px 10px 10px 2px;
                    padding:10px 14px; margin:4px 0; border:1px solid #eee; }

    /* ── Confidence bar ── */
    .conf-label   { font-size:0.82rem; color:#888; margin-bottom:2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
mem.init(st.session_state)

if "eli5_mode" not in st.session_state:
    st.session_state["eli5_mode"] = False

if "pool" not in st.session_state:
    st.session_state["pool"] = None

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _status_badge(status: str) -> str:
    cls = {
        "high":    "badge-high",
        "low":     "badge-low",
        "normal":  "badge-normal",
    }.get(status, "badge-unknown")
    return f'<span class="{cls}">{status.upper()}</span>'


def _risk_card(risk_level: str, what_to_do: str):
    cls = {
        "LOW":    "risk-low",
        "MEDIUM": "risk-medium",
        "HIGH":   "risk-high",
    }.get(risk_level, "risk-medium")

    icons = {"LOW": "✅", "MEDIUM": "⚠️", "HIGH": "🚨"}
    icon  = icons.get(risk_level, "ℹ️")

    st.markdown(
        f'<div class="{cls}"><strong>{icon} Risk Level: {risk_level}</strong>'
        f"<br>{what_to_do}</div>",
        unsafe_allow_html=True,
    )


def _confidence_bar(score: int):
    colour = "#27ae60" if score < 40 else ("#f39c12" if score < 70 else "#e74c3c")
    st.markdown(
        f'<div class="conf-label">Reasoning Confidence: {score}/100</div>'
        f'<div style="background:#eee;border-radius:8px;height:10px;width:100%;">'
        f'<div style="background:{colour};border-radius:8px;height:10px;'
        f'width:{score}%;"></div></div>',
        unsafe_allow_html=True,
    )


def _build_pool(keys: List[str]) -> Optional[GroqClientPool]:
    """Build a GroqClientPool from the provided key list."""
    clean = [k.strip() for k in keys if k.strip()]
    if not clean:
        return None
    try:
        return GroqClientPool(clean)
    except Exception as exc:
        st.error(f"Could not initialise API key pool: {exc}")
        return None


# ---------------------------------------------------------------------------
# Multi-agent pipeline orchestration
# ---------------------------------------------------------------------------

def run_pipeline(
    ocr_text: str,
    pool: GroqClientPool,
    model: str,
) -> Dict:
    """
    Run the full 4-agent pipeline and return a consolidated result dict.

    Keys in returned dict:
      lab_results, interpretations, reasoning, safety
    """
    results: Dict = {}

    # ── Agent 1: Extractor ──────────────────────────────────────────────
    with st.spinner("🔬 Extractor Agent — parsing lab values…"):
        agent = ExtractorAgent(pool, model=model)
        results["lab_results"] = agent.run(ocr_text)
    st.success(f"✅ Extracted {len(results['lab_results'])} lab parameters.")

    # ── Agent 2: Interpreter ────────────────────────────────────────────
    with st.spinner("📖 Interpreter Agent — generating plain-language explanations…"):
        agent = InterpreterAgent(pool, model=model)
        results["interpretations"] = agent.run(results["lab_results"])
    st.success("✅ Interpretations ready.")

    # ── Agent 3: Reasoner ───────────────────────────────────────────────
    with st.spinner("🧠 Reasoning Agent — identifying patterns…"):
        agent = ReasonerAgent(pool, model=model)
        results["reasoning"] = agent.run(
            results["lab_results"],
            results["interpretations"],
        )
    st.success("✅ Pattern analysis complete.")

    # ── Agent 4: Validator + Safety Layer ──────────────────────────────
    with st.spinner("🛡️ Validator & Safety Agent — applying safety checks…"):
        agent = ValidatorAgent(pool, model=model)
        results["safety"] = agent.run(
            results["lab_results"],
            results["reasoning"],
        )
    st.success("✅ Safety review complete.")

    return results


# ---------------------------------------------------------------------------
# Render Results
# ---------------------------------------------------------------------------

def render_results(pipeline_output: Dict, eli5: bool):
    lab_results    = pipeline_output.get("lab_results", [])
    interpretations = pipeline_output.get("interpretations", [])
    reasoning      = pipeline_output.get("reasoning", {})
    safety         = pipeline_output.get("safety", {})

    # Map test_name → interpretation for easy lookup
    interp_map = {i["test_name"]: i for i in interpretations}

    st.markdown("---")

    # ── Section 1: Structured Lab Report ───────────────────────────────
    st.subheader("📋 Structured Lab Report")

    # Build a colour-coded table
    normal_rows  = [r for r in lab_results if r.get("status") == "normal"]
    abnormal_rows = [r for r in lab_results if r.get("status") in ("low", "high")]
    unknown_rows  = [r for r in lab_results if r.get("status") == "unknown"]

    all_sorted = abnormal_rows + unknown_rows + normal_rows  # abnormal first

    if all_sorted:
        # Render as HTML table for colour support
        rows_html = ""
        for r in all_sorted:
            status = r.get("status", "unknown")
            badge  = _status_badge(status)
            bg     = {
                "high":    "#fdedec",
                "low":     "#eaf4fb",
                "normal":  "#eafaf1",
                "unknown": "#f9f9f9",
            }.get(status, "#fff")
            rows_html += (
                f'<tr style="background:{bg};">'
                f'<td style="padding:6px 10px;font-weight:600;">{r["test_name"]}</td>'
                f'<td style="padding:6px 10px;">{r["value"]} {r.get("unit","")}</td>'
                f'<td style="padding:6px 10px;">{r.get("reference_range","N/A")}</td>'
                f'<td style="padding:6px 10px;">{badge}</td>'
                f"</tr>"
            )

        st.markdown(
            f"""
            <table style="width:100%;border-collapse:collapse;font-size:0.9rem;">
              <thead>
                <tr style="background:#1a5276;color:#fff;">
                  <th style="padding:8px 10px;text-align:left;">Test Name</th>
                  <th style="padding:8px 10px;text-align:left;">Your Value</th>
                  <th style="padding:8px 10px;text-align:left;">Reference Range</th>
                  <th style="padding:8px 10px;text-align:left;">Status</th>
                </tr>
              </thead>
              <tbody>{rows_html}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("No lab results could be parsed from the report.")

    # ── Section 2: Per-Test Explanations ───────────────────────────────
    if interpretations:
        st.markdown("---")
        st.subheader("💬 What Your Results Mean")

        for r in all_sorted:
            name  = r["test_name"]
            interp = interp_map.get(name)
            if not interp:
                continue

            status = r.get("status", "unknown")
            icon   = {"high": "🔴", "low": "🔵", "normal": "🟢"}.get(status, "⚪")

            with st.expander(f"{icon} {name} — {r['value']} {r.get('unit','')}"):
                explanation_key = "simple_explanation" if eli5 else "plain_explanation"
                explanation = interp.get(explanation_key) or interp.get("plain_explanation", "")
                st.write(explanation)

    # ── Section 3: Pattern Analysis ────────────────────────────────────
    st.markdown("---")
    st.subheader("🔍 Overall Pattern Analysis")

    _confidence_bar(reasoning.get("confidence_score", 0))
    st.markdown("<br>", unsafe_allow_html=True)

    summary_key = "simple_summary" if eli5 else "summary"
    summary = reasoning.get(summary_key) or reasoning.get("summary", "")
    st.info(summary)

    patterns = reasoning.get("patterns", [])
    if patterns:
        st.markdown("**Patterns observed** *(cautious language — not a diagnosis)*")
        for p in patterns:
            st.markdown(f"- {p}")

    # ── Section 4: Risk Level & Action ─────────────────────────────────
    st.markdown("---")
    st.subheader("🛡️ Safety Assessment & What To Do")

    risk       = safety.get("risk_level", "MEDIUM")
    what_to_do = safety.get("what_to_do", "")
    _risk_card(risk, what_to_do)

    st.markdown("<br>", unsafe_allow_html=True)
    safe_expl_key = "simple_safe_explanation" if eli5 else "safe_explanation"
    safe_text = safety.get(safe_expl_key) or safety.get("safe_explanation", "")
    st.markdown(safe_text)

    # ── Disclaimer (always shown) ───────────────────────────────────────
    st.markdown(
        '<div class="disclaimer">'
        "⚠️ <strong>Disclaimer:</strong> This is NOT medical advice. "
        "The information above is for educational purposes only. "
        "Always consult a qualified healthcare professional for diagnosis, "
        "treatment, or any medical decisions."
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Chat interface
# ---------------------------------------------------------------------------

def render_chat(pool: GroqClientPool, model: str):
    st.markdown("---")
    st.subheader("💬 Ask Follow-Up Questions")
    st.caption(
        "Ask anything about your report. The assistant is grounded in your "
        "actual results but will never diagnose or prescribe."
    )

    # Display history
    history = mem.get_chat_history(st.session_state)
    for msg in history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-user">👤 <strong>You:</strong> {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-bot">🩺 <strong>Assistant:</strong><br>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    # Input
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Your question",
            placeholder="e.g. What does low haemoglobin mean for daily life?",
        )
        submitted = st.form_submit_button("Send")

    if submitted and user_input.strip():
        mem.add_user_message(st.session_state, user_input.strip())

        context   = mem.build_chat_context(st.session_state)
        messages  = mem.get_groq_messages_for_chat(st.session_state, user_input.strip())

        eli5 = st.session_state.get("eli5_mode", False)
        system = context
        if eli5:
            system += "\nExplain in very simple terms, as if to a 10-year-old child."

        with st.spinner("Thinking…"):
            try:
                reply = pool.chat(
                    messages=messages,
                    system=system,
                    model=model,
                    max_tokens=1024,
                    temperature=0.4,
                )
                # Ensure disclaimer is always present in chat replies
                if "educational purposes" not in reply.lower():
                    reply += DISCLAIMER
            except Exception as exc:
                reply = f"⚠️ Error generating response: {exc}"

        mem.add_assistant_message(st.session_state, reply)
        st.rerun()

    if history:
        if st.button("🗑️ Clear Chat History"):
            mem.clear_chat(st.session_state)
            st.rerun()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> Optional[GroqClientPool]:
    with st.sidebar:
        st.markdown("## 🔑 API Keys")
        st.caption(
            "Enter 2–4 Groq API keys. They will be used in round-robin "
            "rotation with automatic fallback."
        )

        keys_input = st.text_area(
            "Groq API Keys (one per line)",
            height=130,
            placeholder="gsk_xxxxxxxxxxxx\ngsk_yyyyyyyyyyyy",
            help="Get free keys at https://console.groq.com",
        )

        model = st.selectbox(
            "Model",
            [
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "qwen/qwen3-32b"
            ],
            index=0,
        )

        st.markdown("---")
        st.markdown("## ⚙️ Settings")

        eli5 = st.toggle(
            "🧒 Explain Like I'm 10 (ELI5)",
            value=st.session_state.get("eli5_mode", False),
        )
        st.session_state["eli5_mode"] = eli5

        st.markdown("---")

        # Key pool status
        pool = st.session_state.get("pool")
        if pool:
            st.markdown("### 🔄 Key Pool Status")
            for slot in pool.status():
                icon = "🟢" if slot["available"] else "🔴"
                cd = f" (cooldown {slot['cooldown_remaining']}s)" if not slot["available"] else ""
                st.caption(f"{icon} Key …{slot['key_suffix']}{cd}")

        st.markdown("---")
        st.markdown("### 📌 About")
        st.info(
            "This tool uses a multi-agent AI pipeline to help you understand "
            "your lab report in plain language.\n\n"
            "**It does NOT provide medical diagnosis or treatment advice.**"
        )

    # Build pool from keys
    raw_keys = [k.strip() for k in keys_input.split("\n") if k.strip()]
    if raw_keys:
        # Only rebuild if keys changed
        current_pool = st.session_state.get("pool")
        current_keys = (
            [s.key for s in current_pool._slots] if current_pool else []
        )
        if raw_keys != current_keys:
            pool = _build_pool(raw_keys)
            st.session_state["pool"] = pool
    else:
        pool = None

    return pool, model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Header
    st.markdown(
        '<p class="main-title">🩺 Explain My Medical Report</p>'
        '<p class="sub-title">Safe Multi-Agent AI System — for educational use only</p>',
        unsafe_allow_html=True,
    )

    # Sidebar — API keys + settings
    pool, model = render_sidebar()

    if not pool:
        st.warning(
            "👈 Please enter at least one Groq API key in the sidebar to get started."
        )
        st.stop()

    # File upload or text input
    st.markdown("### 📤 Upload Your Medical Report")

    col1, col2 = st.columns([3, 2])

    with col1:
        upload_tab, text_tab = st.tabs(["📁 Upload File", "📝 Paste Text"])

        with upload_tab:
            uploaded_file = st.file_uploader(
                "Upload PDF, image (PNG/JPG), or text file",
                type=["pdf", "png", "jpg", "jpeg", "txt", "tiff", "bmp"],
                help="Scanned images require Tesseract-OCR to be installed.",
            )

        with text_tab:
            pasted_text = st.text_area(
                "Paste report text here",
                height=200,
                placeholder="e.g.\nHaemoglobin: 10.2 g/dL  (Normal: 12–16)\nFasting Blood Sugar: 98 mg/dL  (Normal: 70–100)\n...",
            )

    with col2:
        st.markdown("#### 💡 Tips")
        st.markdown(
            "- For PDFs, digital (selectable text) PDFs work best.\n"
            "- For images, ensure the report is clearly photographed.\n"
            "- You can also just paste the text directly.\n"
            "- All processing happens via the Groq API — nothing is stored."
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Determine input source
    ocr_text = ""

    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        with st.spinner("📄 Extracting text from file…"):
            try:
                ocr_text = extract_text(file_bytes, uploaded_file.name)
                st.success(f"✅ Extracted {len(ocr_text)} characters from {uploaded_file.name}")
            except Exception as exc:
                st.error(f"OCR Error: {exc}")
                st.stop()

    elif pasted_text.strip():
        ocr_text = pasted_text.strip()

    # Analyse button
    analyse_clicked = st.button(
        "🔬 Analyse Report",
        type="primary",
        disabled=(not ocr_text.strip()),
        use_container_width=True,
    )

    # Show existing results if available
    already_processed = mem.is_report_processed(st.session_state)

    if analyse_clicked:
        # Clear previous results
        mem.clear_report(st.session_state)

        try:
            pipeline_output = run_pipeline(ocr_text, pool, model)
            mem.set_lab_results(st.session_state, pipeline_output["lab_results"])
            mem.set_pipeline_output(st.session_state, pipeline_output)
            already_processed = True
            st.balloons()

        except Exception as exc:
            st.error(
                f"Pipeline error: {exc}\n\n"
                "Please check your API keys and try again."
            )
            logger.error("Pipeline error:\n%s", traceback.format_exc())
            st.stop()

    # Render results
    if already_processed:
        pipeline_output = mem.get_pipeline_output(st.session_state)
        eli5 = st.session_state.get("eli5_mode", False)
        render_results(pipeline_output, eli5)

        # Chat interface (only available after report is processed)
        render_chat(pool, model)

    elif not analyse_clicked and not ocr_text:
        # Onboarding placeholder
        st.markdown(
            """
            <div style="text-align:center;padding:40px;color:#aaa;">
                <div style="font-size:4rem;">🩺</div>
                <div style="font-size:1.1rem;margin-top:8px;">
                    Upload a medical report or paste the text above, then click
                    <strong>Analyse Report</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
