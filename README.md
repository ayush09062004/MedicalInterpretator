# 🩺 Explain My Medical Report — Safe Multi-Agent System

> **AI-powered lab report explainer built on a 4-agent pipeline with Groq LLMs.**  
> For educational purposes only. Not a substitute for medical advice.

---

## ✨ Features

| Feature | Detail |
|---|---|
| 📄 Multi-format input | PDF (digital + scanned), PNG/JPG images, plain text paste |
| 🤖 4-agent pipeline | Extractor → Interpreter → Reasoner → Validator/Safety |
| 🔑 Multi-key round-robin | 2–4 Groq keys with auto-fallback & cooldown |
| 🎨 Colour-coded report | Red = high, Blue = low, Green = normal |
| 🧒 ELI5 toggle | "Explain Like I'm 10" mode |
| 📊 Confidence score | Visual bar showing reasoning certainty |
| 🛡️ Risk levels | LOW / MEDIUM / HIGH with action guidance |
| 💬 Chat interface | Follow-up Q&A grounded in your actual report |
| ⚠️ Always-on disclaimer | Appended to every AI output |

---

## 🏗️ Architecture

```
User Input (PDF / Image / Text)
        │
        ▼
  utils/ocr.py
  (pdfplumber + pytesseract)
        │
        ▼
  Raw OCR Text
        │
        ▼
┌─────────────────────────────────────────────────────┐
│              Multi-Agent Pipeline                   │
│                                                     │
│  1. ExtractorAgent    → structured JSON lab list    │
│  2. InterpreterAgent  → plain + ELI5 explanations   │
│  3. ReasonerAgent     → patterns + confidence score │
│  4. ValidatorAgent    → safety check + risk level   │
│     + Safety Layer    → disclaimer appended         │
└─────────────────────────────────────────────────────┘
        │
        ▼
  Streamlit UI
  (colour-coded table, risk card, chat)
        │
        ▼
  Chat Interface  ← grounded in report context
```

### File Structure

```
medical_report_app/
├── main.py                  # Streamlit entry-point
├── requirements.txt
├── README.md
├── agents/
│   ├── __init__.py
│   ├── extractor.py         # Agent 1: raw text → JSON
│   ├── interpreter.py       # Agent 2: JSON → plain explanations
│   ├── reasoner.py          # Agent 3: cross-parameter patterns
│   └── validator.py         # Agent 4: safety check + risk level
└── utils/
    ├── __init__.py
    ├── groq_client.py        # Round-robin key pool
    ├── ocr.py                # PDF / image text extraction
    ├── parser.py             # JSON parsing + schema validation
    └── memory.py             # Chat & report session state
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
# Python 3.9+
pip install -r requirements.txt
```

#### OCR support (for scanned PDFs / images)

**Ubuntu / Debian:**
```bash
sudo apt install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

**Windows:**  
Download from https://github.com/UB-Mannheim/tesseract/wiki

### 2. Get Groq API keys

Sign up at https://console.groq.com — the free tier is generous.  
Create 2–4 keys for best round-robin performance.

### 3. Run

```bash
cd medical_report_app
streamlit run main.py
```

Open http://localhost:8501 in your browser.

---

## 🔑 API Key Management

The `GroqClientPool` class (`utils/groq_client.py`) implements:

- **Round-robin** — each request uses the next key in sequence
- **Exponential back-off** — a failed key is benched for 60s, 120s, 240s …
- **Auto-recovery** — benched keys are automatically retried after cooldown
- **Graceful degradation** — if all keys are down, a clear error is shown

```python
pool = GroqClientPool(["gsk_key1", "gsk_key2", "gsk_key3"])
response = pool.chat(messages=[...], model="llama3-70b-8192")
```

---

## 🤖 Agent Details

### 1. Extractor Agent
- **Input:** raw OCR text  
- **Output:** `[{test_name, value, unit, reference_range, status}, ...]`
- **Model temperature:** 0.1 (highly deterministic)

### 2. Medical Interpreter Agent
- **Input:** structured lab list  
- **Output:** `[{test_name, plain_explanation, simple_explanation}, ...]`
- **Rules:** explain each test independently, no cross-inference, no diagnosis

### 3. Reasoning Agent
- **Input:** lab list + interpretations  
- **Output:** `{patterns[], confidence_score, summary, simple_summary}`
- **Rules:** cautious language only ("may suggest", "can be associated with")

### 4. Validator / Critic + Safety Agent
- **Input:** lab list + reasoning  
- **Output:** `{risk_level, what_to_do, safe_explanation, simple_safe_explanation}`
- **Rules:** removes diagnoses, reduces overconfidence, assigns LOW/MEDIUM/HIGH, appends disclaimer

---

## ⚠️ Safety Rules (Enforced in Every Agent)

1. ❌ NEVER give a diagnosis
2. ❌ NEVER suggest medication
3. ✅ ALWAYS use uncertainty language
4. ✅ ALWAYS include disclaimer
5. ✅ Risk level always visible
6. ✅ "Consult a doctor" for HIGH risk

---

## 🛠️ Supported Models

| Model | Context | Best for |
|---|---|---|
| `llama3-70b-8192` | 8 192 | Best quality (default) |
| `llama3-8b-8192` | 8 192 | Fastest / lowest cost |
| `mixtral-8x7b-32768` | 32 768 | Long reports |
| `gemma2-9b-it` | 8 192 | Alternative |

---

## 🧪 Testing with Sample Input

Paste this into the text box to test quickly:

```
Patient Name: John Doe
Date: 2024-01-15

Complete Blood Count (CBC):
Haemoglobin: 9.8 g/dL       Reference: 13.5-17.5 g/dL
WBC Count: 11.2 x10³/µL     Reference: 4.5-11.0 x10³/µL
Platelets: 145 x10³/µL      Reference: 150-400 x10³/µL

Metabolic Panel:
Fasting Blood Glucose: 112 mg/dL    Reference: 70-100 mg/dL
HbA1c: 6.2%                          Reference: Below 5.7%
Serum Creatinine: 0.9 mg/dL          Reference: 0.6-1.2 mg/dL
eGFR: 88 mL/min/1.73m²              Reference: >60

Lipid Panel:
Total Cholesterol: 215 mg/dL    Reference: <200 mg/dL
LDL Cholesterol: 138 mg/dL      Reference: <100 mg/dL
HDL Cholesterol: 42 mg/dL       Reference: >40 mg/dL
Triglycerides: 178 mg/dL        Reference: <150 mg/dL

Thyroid:
TSH: 2.1 mIU/L    Reference: 0.4-4.0 mIU/L
```

---

## 📄 License

MIT — see LICENSE file.

---

*Built with ❤️ using Streamlit + Groq + LLaMA 3*
