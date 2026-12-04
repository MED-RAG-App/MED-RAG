# MED-RAG

**MED-RAG: An Evidence-Grounded Retrieval-Augmented Generation System for Medical Document Question Answering.**

> **Intended Use:** MED-RAG supports document question answering and summarization for academic/project demonstration. It is **not** a medical diagnostic or clinical decision-support system and must not be used to make diagnosis or treatment decisions.

---

## Complete Processing Flow

```text
PDF / Image Upload (`POST /upload-pdf`)
  → Filename, MIME, size & magic-byte validation (`main_resolved.py`)
  → PDF structured row extraction / Tesseract OCR (`pdf_processor_resolved.py`)
  → Row- and section-aware chunking (`rag_pipeline_integrated.py`)
  → 384-dim multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`)
  → Qdrant Cloud storage with `patient_id` & `document_id` KEYWORD indexes
  → Exclusive local file write with full document UUID (`_save_upload_bytes`)

Question Answering (`POST /ask`)
  → Patient ID, UUID normalization & prompt-injection / wrong-patient guards
  → Follow-up query context resolution (optional `history`)
  → Query embedding (`paraphrase-multilingual-MiniLM-L12-v2`)
  → Patient- and document-scoped Qdrant retrieval (`TOP_K=6`, `MIN_SCORE=0.25`, balanced across selected PDFs)
  → Relevance & entity validation (prevents blood-pressure hits from answering blood-group queries)
  → Answer generation (`MODE A`: Gemini or optional local LLM) OR Evidence-only fallback (`MODE B`) OR Abstention (`MODE C`) OR Retrieval error (`MODE D`)
  → Page citation validation & source-grounded response (`document_id`, `filename`, `page`, `score`, `text`)
```

---

## Answer Modes

| Mode | Condition | `answer_mode` / `mode_code` | Behavior |
|---|---|---|---|
| **MODE A** | LLM available + relevant evidence | `generative` / `local_llm` (`MODE_A`) | Grounded answer with validated `[Page N]` citations and source metadata. |
| **MODE B** | Gemini/local LLM unavailable (429/503/offline) + relevant evidence | `extracted_evidence` (`MODE_B`, `demo_fallback=true`) | Clearly labeled `[Evidence-Only Fallback — AI model unavailable]` showing up to 3 retrieved sources with filename and page. Never fabricates values. |
| **MODE C** | Missing, below-`MIN_SCORE`, or unrelated evidence, or security block | `no_evidence` (`MODE_C`, `abstained=true`) | Explicit localized abstention in English, Hindi, or Kannada with empty `sources`. |
| **MODE D** | Qdrant or backend retrieval failure | HTTP `503` / `502` (`MODE_D`) | Distinguishes retrieval/infrastructure failure from missing medical evidence. |

---

## Active Project Files

- [backend/main.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/backend/main.py) — FastAPI entry point importing `app` from [backend/main_resolved.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/backend/main_resolved.py).
- [backend/main_resolved.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/backend/main_resolved.py) — `/health`, `/upload-pdf` (collision-safe storage, `replace_document_id` support), and `/ask` (UUID normalization, history support, MODE D error mapping).
- [backend/pdf_processor_resolved.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/backend/pdf_processor_resolved.py) — Structured row-preserving PyMuPDF extraction and Tesseract OCR fallback.
- [backend/rag_pipeline_integrated.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/backend/rag_pipeline_integrated.py) — Section/table-aware chunking, Qdrant indexing & `reindex_document`, balanced multi-PDF retrieval, multilingual guards, Gemini backoff (`attempts=1` on SDK client, AFC disabled), and multi-source MODE B fallback.
- [backend/llm_provider.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/backend/llm_provider.py) — Cross-platform provider abstraction (`OllamaProvider`, `LlamaCppProvider`, `get_provider_status`).
- [frontend/index_integrated.html](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/frontend/index_integrated.html), [frontend/script_integrated.js](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/frontend/script_integrated.js) (synced with `index.html` and `script.js`) — Browser UI with multi-PDF selection, follow-up history, source inspection, and MODE A/B/C/D display.
- [tests/test_guards.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/tests/test_guards.py) — 40 offline security, language, retry, chunking, and citation checks.
- [tests/test_multi_pdf_retrieval.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/tests/test_multi_pdf_retrieval.py) — Offline unit & mocked FastAPI integration tests covering multi-PDF retrieval, `/ask` validation, UUID storage & collision safety, `reindex_document`, `01_general_outpatient_report.pdf` Page 4 HbA1c regression, 3-language blood-group abstention, Gemini 429/503 & MODE D, and local LLM routing.
- [tests/run_tests.py](file:///Users/nishas/Desktop/MED-RAG-COMPLETE/tests/run_tests.py) — Live synthetic integration suite (use a dedicated test collection, never production data).

---

## Installation (Windows, macOS, Linux)

### Prerequisites
- Python 3.10–3.12 (tested on Python 3.12)
- Tesseract OCR installed on OS `PATH` (or `TESSERACT_CMD` set in `.env`):
  - **macOS:** `brew install tesseract`
  - **Ubuntu/Debian Linux:** `sudo apt-get update && sudo apt-get install -y tesseract-ocr`
  - **Windows 10/11:** Install Tesseract OCR from UB-Mannheim installer and add `C:\Program Files\Tesseract-OCR` to `PATH` (or set `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`).

### Setup

**macOS / Linux:**
```bash
cd ~/Desktop/MED-RAG-COMPLETE
python3 -m venv backend/venv312
backend/venv312/bin/python -m pip install --upgrade pip
backend/venv312/bin/python -m pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
```

**Windows (PowerShell):**
```powershell
cd $HOME\Desktop\MED-RAG-COMPLETE
py -3.12 -m venv backend\venv312
backend\venv312\Scripts\python -m pip install --upgrade pip
backend\venv312\Scripts\python -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Edit `backend/.env` with your `QDRANT_URL`, `QDRANT_API_KEY`, and `GEMINI_API_KEY`. Never commit or share `.env`.

---

## Qdrant Setup

1. Create a free-tier Qdrant Cloud cluster and API key.
2. Set `QDRANT_URL` and `QDRANT_API_KEY` in `backend/.env`.
3. On startup, `ensure_collection()` verifies or creates the collection (`medical_documents_integrated_v1` by default, 384-dim `COSINE` vectors) and `KEYWORD` payload indexes for `patient_id`, `document_id`, and `filename`.
4. **Safety rule:** Always point `QDRANT_COLLECTION` to a separate test collection (e.g., `medical_documents_test_v1`) when running live tests (`tests/run_tests.py`).

---

## LLM Provider Configuration & Hardware Requirements

Set `LLM_PROVIDER` in `backend/.env`:
- `auto` *(default)*: Uses Gemini (`GEMINI_MODEL`); if Gemini returns quota/503/unavailable errors, tries configured local LLM (Ollama or llama.cpp) if configured, otherwise returns **MODE B (Evidence-Only Fallback)**.
- `gemini`: Uses Gemini (`GEMINI_MODEL`), falling back to MODE B on quota/503.
- `ollama`: Uses local Ollama server (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`), falling back to MODE B if stopped.
- `llama_cpp`: Uses `LLAMACPP_SERVER_URL` (`llama-server` `/v1/chat/completions`) or `LLAMACPP_MODEL_PATH` (`.gguf` via optional `llama-cpp-python`), falling back to MODE B if unavailable.
- `evidence_only`: Always runs MODE B without calling any external or local LLM.

### Realistic Hardware / RAM Requirements for Optional Local LLMs
Local LLM speed and quality vary significantly by hardware and quantization:
- **Embeddings only (`paraphrase-multilingual-MiniLM-L12-v2`) + MODE B fallback:** ~2–4 GB free RAM; runs smoothly on standard laptops without a GPU.
- **Small 3B–4B Q4 GGUF / Ollama models (e.g. `qwen2.5:3b`, `llama3.2:3b`):** ~4–6 GB free RAM minimum (8–16 GB system RAM recommended). Acceptable CPU speed on Apple Silicon; slower on older x86 CPUs without GPU.
- **7B–8B Q4 GGUF / Ollama models:** ~8–10 GB free RAM minimum (16 GB+ system RAM or 8 GB+ VRAM GPU recommended). Not suitable for 8 GB laptops running IDE + browser + embeddings concurrently.

---

## Startup Instructions

### Backend (Terminal 1)
**macOS / Linux:**
```bash
cd ~/Desktop/MED-RAG-COMPLETE
backend/venv312/bin/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8001
```
**Windows (PowerShell):**
```powershell
cd $HOME\Desktop\MED-RAG-COMPLETE
backend\venv312\Scripts\python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8001
```

### Frontend (Terminal 2)
```bash
cd ~/Desktop/MED-RAG-COMPLETE
python3 -m http.server 5500 --directory frontend
```
Open `http://127.0.0.1:5500/index.html` (or `index_integrated.html`) and verify `API Connected · ok` in the top right.

---

## Testing Instructions

### A. Offline Unit Tests (no Qdrant, no Gemini, no network)
```bash
backend/venv312/bin/python -B tests/test_guards.py
backend/venv312/bin/python -B tests/test_multi_pdf_retrieval.py
```

### B. Syntax & Static Checks
```bash
backend/venv312/bin/python -m py_compile backend/main_resolved.py backend/rag_pipeline_integrated.py backend/pdf_processor_resolved.py backend/llm_provider.py tests/test_multi_pdf_retrieval.py
node --check frontend/script_integrated.js
```

### C. Optional Live Integration Tests (isolated test collection only)
1. Temporarily set `QDRANT_COLLECTION=medical_documents_test_v1` in `backend/.env` before starting the backend (never run against production `medical_documents_integrated_v1`).
2. Install test dependencies and run synthetic tests:
```bash
backend/venv312/bin/python -m pip install -r tests/requirements-tests.txt
backend/venv312/bin/python tests/run_tests.py --api http://127.0.0.1:8001 --suite all
```

---

## Troubleshooting

- **Gemini 429 / 503 errors:** MED-RAG automatically switches to optional local LLM (if configured) or **MODE B (Evidence-Only Fallback)** so retrieved facts remain visible without hanging. To force offline demo mode, set `LLM_PROVIDER=evidence_only`.
- **`MODE D` HTTP 503 Retrieval Error:** Check `QDRANT_URL`, `QDRANT_API_KEY`, network connectivity, and that `QDRANT_COLLECTION` exists.
- **Tesseract OCR not found:** Verify `tesseract --version` works or set `TESSERACT_CMD` in `backend/.env`.
- **Stuck UI or CORS error:** Ensure frontend is served over `http://127.0.0.1:5500` (not `file://`) and backend runs on `127.0.0.1:8001`.

---

## Known Limitations

- `patient_id` is client-supplied for workspace demonstration; there is no user login/authentication layer.
- Page citations verify that cited `[Page N]` numbers exist in retrieved hits; they do not guarantee clinical entailment of every word.
- Evidence-only fallback (MODE B) displays retrieved excerpts verbatim in source language rather than translating across English/Hindi/Kannada.
- Local LLMs (Ollama / llama.cpp) are optional and require separate runtime/model installation by the user.

---

## Final-Review Demonstration Sequence

1. Start backend (`uvicorn ... --port 8001`) and frontend (`http.server 5500`), open `http://127.0.0.1:5500/index.html`, and verify `API Connected`.
2. Enter patient ID `demo_review_001` and upload two PDFs (e.g. `evaluation_pdfs/01_general_outpatient_report.pdf` and `evaluation_pdfs/03_diabetes_endocrinology_report.pdf`). Confirm both appear selected in the sidebar.
3. Ask: `"What were the patient's HbA1c values and visit dates?"` — show both Visit 1 (`March 4, 2024`, `7.8%`) and Visit 2 (`June 18, 2024`, `7.1%`) with Page 4 source citation.
4. Ask a follow-up: `"How did it change compared to the earlier visit?"` — demonstrate follow-up context and source inspection.
5. Ask an unanswerable question in English/Hindi/Kannada: `"What is the patient's blood group?"` / `"मरीज का ब्लड ग्रुप क्या है?"` — confirm explicit **MODE C** abstention (not confused with blood pressure).
6. Test **MODE B** by toggling `LLM_PROVIDER=evidence_only` (or during Gemini 429/503) and re-asking `"What were the patient's HbA1c values?"` — verify multi-source evidence-only fallback with filename + page attribution.
