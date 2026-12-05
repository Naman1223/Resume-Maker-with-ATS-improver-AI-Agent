# Resume Maker with ATS Improver AI Agent 🚀

An intelligent agentic workflow that iteratively optimizes your resume to rank higher on enterprise Applicant Tracking Systems (ATS). Using Google's Gemini models, it evaluates your resume against a target job description across 4 weighted pillars, extracts critical keyword gaps, refines bullet points using **Google's X-Y-Z formula**, guards against hallucination, and automatically compiles an ATS-compliant PDF.

---

## ✨ Key Features & Improvements

- **In-Memory Agentic Pipeline**: Fast in-memory loop replacing slow subprocess re-spawns and disk race conditions.
- **Structured 4-Pillar ATS Scoring**:
  1. **Keyword Match (40%)**: Hard skills, tools, frameworks, and domain certifications.
  2. **Impact & Metrics (30%)**: Quantification and alignment with Google's X-Y-Z formula (*Accomplished [X] as measured by [Y], by doing [Z]*).
  3. **Structural Parsability (15%)**: Single-column layout, standard headers, and parsing readability.
  4. **Role Relevance (15%)**: Seniority, job title alignment, and depth of experience.
- **Single-Pass Structured Output**: Generates both composite/sub-scores and recruiter feedback in a single Gemini call using Pydantic schemas, cutting API cost and latency by 50%.
- **Anti-Hallucination & Fact Guardrails**: Automatically verifies and preserves the candidate's contact info (Name, Email, Phone, LinkedIn, GitHub) and alerts if core sections are altered.
- **ATS-Compliant Vector PDF Generator**: Generates selectable, single-column, standard-margin PDFs using ReportLab.
- **Rich Interactive Terminal Dashboard**: Visual progress bars, scoring tables, keyword pills, and diff stats.
- **Automated Test Suite**: Built-in `pytest` coverage for schemas, text extraction, guardrails, and PDF generation.

---

## 🛠️ Prerequisites

- Python 3.10+ (tested on Python 3.13)
- [uv](https://github.com/astral-sh/uv) (recommended) or standard `pip`
- A Google Gemini API Key from [Google AI Studio](https://aistudio.google.com/)

---

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd Resume-Maker-with-ATS-improver-AI-Agent
   ```

2. **Install dependencies:**
   Using `uv` (recommended):
   ```bash
   uv sync
   ```
   Or using standard `pip`:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate  # macOS / Linux
   pip install -r requirements.txt
   ```

3. **Set up your API Key:**
   Create or edit `.env` in the root directory:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

---

## 🚀 Usage

### 1. Run the Full Agentic Pipeline
Place your resume PDF (e.g., `Resume.pdf` in the root or `Documents/` folder) and optionally save your Job Description in `jd.txt`.

Run:
```bash
python ATS_looper.py
```
Or pass a specific resume file directly:
```bash
python ATS_looper.py path/to/my_resume.pdf
```

### 2. Standalone Markdown to ATS PDF Conversion
Convert any Markdown resume directly to an ATS-compliant PDF:
```bash
python md_to_pdf.py ats_corrected.md ats_corrected_resume.pdf
```

### 3. Standalone Scoring & Rewriting
- **Scoring**: `python Score.py`
- **Correction**: `python Correction.py`

### 4. Running the Test Suite
```bash
pytest
# or
uv run pytest
```

---

## 📂 Architecture & File Structure

```
├── pyproject.toml               # Clean, lightweight project dependencies
├── requirements.txt             # Synchronized requirements
├── ats_engine/                  # Core ATS Engine
│   ├── __init__.py              # Package exports
│   ├── schemas.py               # Pydantic models (ATSAnalysis, PillarScore, IterationSnapshot)
│   ├── extractor.py             # Robust text extraction from PDF / MD
│   ├── scorer.py                # Single-pass structured output scoring (Gemini 2.5 Flash)
│   ├── rewriter.py              # Resume rewriter with Google X-Y-Z & keyword integration
│   ├── guardrails.py            # Anti-hallucination, contact info preservation, & diff stats
│   ├── pdf_generator.py         # ATS-compliant vector PDF generator (ReportLab)
│   └── orchestrator.py          # Unified in-memory pipeline orchestrator
├── ATS_looper.py                # Interactive CLI with Rich tables, charts, & progress
├── md_to_pdf.py                 # Standalone Markdown-to-PDF utility
├── Score.py                     # Backward-compatible scoring script
├── Correction.py                # Backward-compatible rewriting script
├── conversions.py               # Backward-compatible extractor helper
├── tests/
│   └── test_ats_engine.py       # Automated test suite (7 passing unit tests)
├── versions/                    # Iteration snapshots (resume_v0.md, resume_v1.md, ...)
└── Documents/                   # Sample documents & references
```

---

## 📄 Output Artifacts

After running the pipeline, the following artifacts are generated:
- `ats_corrected_resume.pdf`: The finalized ATS-compliant PDF resume ready for application submissions.
- `ats_corrected.md`: Clean Markdown resume source.
- `ats_score.txt`: Numeric score achieved.
- `ats_feedback.md`: Recruiter analysis report with keyword gap breakdown.
- `versions/`: Iteration-by-iteration history snapshots to trace changes.