# BidSure AI - Multi-Agent AI-Based Tender Compliance Auditing System

## 1. Project Overview

**BidSure AI** is a Python and Streamlit application for automated procurement tender compliance auditing. It ingests tender PDFs, extracts mandatory vendor submission requirements, evaluates one or more vendor PDF bundles against those requirements using deterministic rules and local large language model (LLM) verification, and presents an auditable compliance matrix with page-level evidence in an interactive dashboard.

The system is designed as a **human-in-the-loop decision-support tool** rather than a replacement for statutory or human verification. Uncertain, unreadable, or contradictory items are routed to manual review rather than silently auto-accepted.

---

## 2. Problem Statement

Reviewing public procurement tender submissions (such as GeM, IOCL, CPWD, NTPC, BHEL, ONGC, and HPCL bids) is time-consuming and error-prone:

- **Mixed tender phrasing:** Mandatory submission checklists appear alongside informational formats, blank proformas, and post-award references.
- **Document diversity and scan quality:** Vendors submit digital and scanned PDFs under varied titles and aliases.
- **Substantive condition gaps:** Keyword presence alone cannot verify expired Bank Guarantees, mismatched legal entity names across certificates, or conflicting financial turnover figures.
- **Security and privacy risks:** Uploaded vendor PDFs may contain sensitive identifiers (PAN, GSTIN, phone numbers, emails, bank account numbers) as well as untrusted text that must be sanitized before LLM inference and escaped before UI rendering.

---

## 3. Proposed Solution

BidSure AI implements a **deterministic sequential five-agent workflow** coordinated by `ComplianceOrchestrator` (`agents/orchestrator.py`) over a shared in-memory `WorkflowState` (`agents/contracts.py`):

1. **Two-pass tender requirement extraction:** Combines weighted page scoring, mandatory-phrase regex matching, 7-layer document alias normalization, and conditional Pass-2 LLM batch verification (`True` / `False` / `None`), with explicit human confirmation before uncertain candidates enter `required_doc_keys`.
2. **Two-pass vendor document verification:** Combines deterministic regex/alias matching (`match_page_for_document()`) with grounded Pass-2 LLM verification (`verify_page_content()` / `check_document()`), OCR readability assessment, and verbatim snippet grounding (`_is_evidence_grounded()`).
3. **Contradiction detection:** Validates Bank Guarantee expiry dates against extracted tender submission deadlines and checks cross-document legal entity name and financial turnover consistency.
4. **Defense-in-depth safeguards:** Strips prompt-injection patterns, masks PII at presentation and persistence boundaries (`mask_pii_for_presentation()`), escapes UI HTML, and emits redacted structured JSON monitoring logs.

---

## 4. Key Features

- **Upload-Driven Multi-Vendor Audit:** Upload one tender PDF and 1–10 vendor PDF bundles through `app.py` (no chat or free-form prompt interface).
- **Digital PDF + OCR Fallback:** Extracts digital text via PyMuPDF (`fitz`) and falls back to 150 DPI grayscale/upscaled Tesseract OCR (`--oem 3 --psm 3`) when digital text is sparse (`< 50` chars) and visuals are present.
- **67 Canonical Document Types & 7-Layer Normalization:** Normalizes aliases, acronyms, and learned synonyms (`agents/internal/document_aliases.py` and `alias_learner.py`).
- **Human-in-the-Loop Manual Review:** Surfaces uncertain tender requirement candidates (`Requires Manual Review` with category, pages, confidence, and reason) for checkbox confirmation, and flags `unreadable` or contradictory vendor items in the compliance matrix.
- **Contradiction & Validity Checks:**
  - Bank Guarantee expiry comparison against extracted tender deadlines (routing missing/invalid/ambiguous dates or tenders with relative validity offsets to manual review).
  - Cross-document legal entity name normalization and conflict detection.
  - Same-financial-year turnover comparison (excluding non-comparable balance-sheet items such as Total Assets or Net Worth).
- **Interactive Evidence Inspector:** AgGrid compliance matrix (`allow_unsafe_jscode=False`) paired with a `streamlit-pdf-viewer` pane that scrolls to the cited evidence page.
- **PII Masking & Structured Telemetry:** Masks PAN, GSTIN, email, phone, and 9–18 digit bank account numbers before database persistence and UI rendering, and writes single-line JSON events via `bidsure.monitoring`.

---

## 5. Multi-Agent Architecture

All five agents inherit from `BaseAgent` (`agents/base.py`), which records UTC timing, captures exceptions, emits structured monitoring events, and returns an `AgentResult` dataclass.

| # | Agent | Module | Responsibility |
|---|---|---|---|
| 1 | `TenderAnalysisAgent` | `agents/tender_analysis_agent.py` | Extracts tender PDF pages (if not supplied), runs `extract_requirements()`, and extracts `tender_deadline` via `extract_tender_deadline()`. |
| 2 | `RequirementValidationAgent` | `agents/requirement_validation_agent.py` | Filters `Rejected` entries, retains `manual_review_documents` separately, requires explicit `confirmed_manual_keys` before adding uncertain candidates to `required_doc_keys`, and deduplicates active keys. |
| 3 | `VendorDocumentAgent` | `agents/vendor_document_agent.py` | Runs `process_vendor()` over one vendor folder against `required_doc_keys` and optional `tender_deadline`. |
| 4 | `ComplianceAssessmentAgent` | `agents/compliance_assessment_agent.py` | Normalizes keys, masks PII in `evidence` and `reason` fields, formats matrix rows (`Given (P#)`, `⚠️ Unreadable`, `⚠️ Manual Review`, `❌ Missing`), and computes `present / total * 100`. |
| 5 | `ReportingAgent` | `agents/reporting_agent.py` | Compiles `compiled_results`, `matrix_table_rows`, and MongoDB-ready `evaluation_payloads` with defensive PII masking and without performing direct DB writes. |

---

## 6. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Web UI | Streamlit (`streamlit==1.58.0`), `streamlit-aggrid==1.2.1.post2`, `streamlit-pdf-viewer==0.0.29` |
| Local LLM Runtime | Ollama (`ollama==0.6.2`) at `http://127.0.0.1:11434`, model `gemma3:4b` (`format="json"`, `temperature=0`) |
| PDF & OCR | PyMuPDF (`PyMuPDF==1.27.2.3`), `pytesseract==0.3.13`, `pillow==12.2.0`, Tesseract OCR |
| Matching & Data | `RapidFuzz==3.14.5`, `pandas==3.0.1`, Python `re` / `unicodedata` |
| Database | MongoDB Atlas (`pymongo==4.16.0`) |

---

## 7. Project Workflow

```text
Tender PDF Upload (app.py)
  │
  ▼
ComplianceOrchestrator.run_tender_pipeline()
  ├── TenderAnalysisAgent       ──► extract_pdf_pages() + extract_requirements() + extract_tender_deadline()
  └── RequirementValidationAgent──► Verified keys -> required_doc_keys; uncertain -> manual_review_documents (awaiting UI confirmation)
  │
  ▼
Vendor PDF Bundle Upload(s) (app.py)
  │
  ▼
ComplianceOrchestrator.run_vendor_step()  [per vendor]
  ├── VendorDocumentAgent       ──► process_vendor()
  │                                   ├── Pass 1: match_page_for_document() + readability & BG expiry checks
  │                                   ├── Pass 2: check_document() / verify_page_content() via Ollama gemma3:4b + _is_evidence_grounded()
  │                                   └── Cross-doc: apply_cross_document_checks() (entity names & FY turnover)
  ├── ComplianceAssessmentAgent ──► mask_pii_for_presentation() + matrix row & score calculation
  └── ReportingAgent            ──► compiled_results + matrix_table_rows + evaluation_payloads
  │
  ▼
MongoDB Atlas Persistence (database/mongodb.py) & AgGrid / PDF Viewer Dashboard (app.py)
```

---

## 8. How to Install and Run

### Prerequisites
- **Python 3.11**
- **Tesseract OCR** installed (default configured path in `agents/internal/pdf_processing.py`: `C:\Program Files\Tesseract-OCR\tesseract.exe`)
- **Ollama** running locally at `http://127.0.0.1:11434` with `gemma3:4b` pulled:
  ```bash
  ollama pull gemma3:4b
  ```
- **MongoDB Atlas** URI configured in `.streamlit/secrets.toml` (required at startup by `database/mongodb.py`).

### Installation & Launch
```bash
git clone https://github.com/Abhishek0ss/BidSure-MultiAgent.git
cd BidSure-MultiAgent
python -m venv venv
```

Activate the virtual environment:
- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

Install dependencies and run the Streamlit app:
```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 9. Configuration and Environment Variables

Create `.streamlit/secrets.toml` locally (ignored by Git):

```toml
MONGO_URI = "mongodb+srv://<username>:<password>@<cluster-url>/?retryWrites=true&w=majority"
```

Runtime defaults in source code:
- **Ollama Host & Timeout:** `http://127.0.0.1:11434`, `timeout=300` (`agents/internal/ollama_client.py`).
- **Ollama Model:** `gemma3:4b` (`agents/internal/ollama_client.py` and `agents/internal/evidence_verification.py`).
- **MongoDB Database & Collections:** `tender_audit_db` with `tenders`, `vendors`, and `evaluation_results` (`database/mongodb.py`).
- **Tesseract Binary Path:** `C:\Program Files\Tesseract-OCR\tesseract.exe` (`agents/internal/pdf_processing.py`).

---

## 10. Project Structure

```text
BidSure-MultiAgent/
├── app.py                                  # Streamlit UI, uploads, AgGrid dashboard & PDF viewer
├── agents/
│   ├── base.py                             # BaseAgent timing, error capture & structured logging
│   ├── contracts.py                        # AgentResult & WorkflowState dataclasses
│   ├── orchestrator.py                     # ComplianceOrchestrator sequential coordinator
│   ├── tender_analysis_agent.py            # Agent 1: Tender ingestion & requirement extraction
│   ├── requirement_validation_agent.py     # Agent 2: Validation & manual-review confirmation gate
│   ├── vendor_document_agent.py            # Agent 3: Vendor bundle processing wrapper
│   ├── compliance_assessment_agent.py      # Agent 4: Scoring, PII masking & review flagging
│   ├── reporting_agent.py                  # Agent 5: Matrix & payload assembly
│   └── internal/
│       ├── alias_learner.py                # Learned alias store persistence (alias_store.json)
│       ├── document_aliases.py             # 7-layer normalization & 67 canonical document types
│       ├── document_keywords.py            # Per-document keyword dictionaries
│       ├── document_matching.py            # Deterministic matcher & context guards
│       ├── evidence_verification.py        # Readability, grounding, BG expiry, cross-doc & LLM checks
│       ├── llm_verification.py             # Pass-2 tender batch LLM verification
│       ├── monitoring.py                   # Structured JSON logging & PII masking
│       ├── ollama_client.py                # Local Ollama client wrapper (gemma3:4b)
│       ├── pdf_processing.py               # PyMuPDF text extraction + Tesseract OCR fallback
│       ├── requirement_extraction.py       # Tender page windowing & confidence routing
│       ├── rule_extraction.py              # Sentence splitting & mandatory-phrase matching
│       ├── vendor_processing.py            # Two-pass vendor PDF evaluation loop
│       └── ...                             # Technical specification extraction helpers
├── database/
│   └── mongodb.py                          # MongoDB Atlas CRUD operations
├── tests/                                  # Unit and regression test suite (unittest)
├── requirements.txt                        # Pinned Python dependencies
├── paper.md                                # Research paper draft
├── BIDSURE_AI_COMPLETE_TECHNICAL_DOCUMENTATION.md
└── .gitignore
```

*(Note: Local `eval/`, `evaluation/`, `backups/`, `uploads/`, `venv/`, and `.streamlit/secrets.toml` are excluded from the public repository via `.gitignore`.)*

---

## 11. Testing

Run the offline unit and regression test suite (uses mocked LLM and mocked MongoDB; `test_live_ollama_optional.py` skips unless explicitly enabled):

```bash
python -m unittest discover -s tests
```

Run individual test modules, for example:
```bash
python -m unittest tests/test_document_verification.py tests/test_requirement_extraction.py tests/test_monitoring.py tests/test_streamlit_security.py -v
```

Test modules in `tests/`:
- `test_agent_contracts.py` — `AgentResult`, `WorkflowState`, and `ComplianceOrchestrator` contracts.
- `test_compliance_assessment.py` — Score parity with unreadable/manual-review items.
- `test_document_verification.py` — Bid Security vs. BSD, BG safeguards, BG expiry & Pass-2 `reference_date` propagation, GST vs. non-GST separation, cross-document entity/turnover consistency, and OCR readability.
- `test_evidence_explainability.py` — Deterministic, LLM-assisted, and human-review explanation preservation.
- `test_llm_safety.py` — Pass-2 fail-closed behavior and prompt-injection sanitization.
- `test_monitoring.py` — JSON log redaction and `mask_pii_for_presentation()`.
- `test_requirement_extraction.py` — Confidence boundaries (`39/40/64/65`), manual-review routing, and human confirmation gating.
- `test_streamlit_security.py` — HTML escaping, confidence clamping, `AgGrid` JS safety, and manual-review UI confirmation (`AppTest`).
- `test_live_ollama_optional.py` — Optional live Ollama smoke test.

---

## 12. Limitations

- **Startup Database Dependency:** `database/mongodb.py` requires a reachable MongoDB Atlas URI at module import time and raises `RuntimeError` if unavailable; there is no offline fallback mode.
- **Hardcoded Windows OCR Path:** `agents/internal/pdf_processing.py` sets `tesseract.exe` to `C:\Program Files\Tesseract-OCR\tesseract.exe`, requiring adjustment on Linux/macOS or custom Windows installs.
- **No External Registry Authentication:** The system inspects document content and formatting patterns; it does not query live GST portals, ICAI UDIN registries, or bank payment APIs.
- **Relative BG Validity Offsets:** When a tender specifies a relative BG validity period (e.g., *"45 days beyond bid submission"*), `extract_tender_deadline()` conservatively returns `None` and routes the BG to manual review rather than computing date offsets.
- **Single-Page LLM Context:** Pass-2 vendor verification evaluates candidate pages individually rather than summarizing multi-page financial statements in one prompt.

---

## 13. Future Scope

- Optional offline/local-storage mode when MongoDB Atlas is not configured.
- Cross-platform Tesseract path configuration via environment variable.
- Offset-aware Bank Guarantee validity calculation and corrigendum deadline reconciliation.
- Explicit submission-level `WRONG_DOCUMENT` distinction in `ComplianceAssessmentAgent`.
- Optional integration with authorized external verification APIs (GSTN, UDIN, bank/SFMS).

---

## 14. Contributors and License

- **License:** Distributed under the **MIT License** (as declared in the repository metadata).
- **Repository:** [https://github.com/Abhishek0ss/BidSure-MultiAgent.git](https://github.com/Abhishek0ss/BidSure-MultiAgent.git)
