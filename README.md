<div align="center">

# MED-RAG

### An Evidence-Grounded Retrieval-Augmented Generation System for Medical Document Question Answering

[![Python](https://img.shields.io/badge/Python-3.10--3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Vector%20Database-Qdrant-DC244C)](https://qdrant.tech/)
[![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Status](https://img.shields.io/badge/Project-Academic%20Demonstration-informational)](#intended-use-and-safety)

**Upload medical documents. Ask questions in natural language. Inspect the retrieved evidence and its source.**

</div>

> **Intended use and safety:** MED-RAG is an academic project demonstration for question answering and summarization over uploaded medical documents. It is **not** a medical diagnostic system or clinical decision-support system. Do not use it to make diagnosis, medication, or treatment decisions. Answers must be checked against the original documents by a qualified healthcare professional.

---

## Table of contents

- [Overview](#overview)
- [Key capabilities](#key-capabilities)
- [System architecture](#system-architecture)
- [Processing workflow](#processing-workflow)
- [Answer modes](#answer-modes)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [LLM provider configuration](#llm-provider-configuration)
- [Testing and current verification status](#testing-and-current-verification-status)
- [Troubleshooting](#troubleshooting)
- [Known limitations and security considerations](#known-limitations-and-security-considerations)
- [Demonstration scenario](#demonstration-scenario)
- [Disclaimer](#disclaimer)

## Overview

Medical information is often spread across laboratory reports, prescriptions, discharge summaries, and other PDF documents. Finding a particular value or comparing information between reports can require time-consuming manual review.

MED-RAG applies **Retrieval-Augmented Generation (RAG)** to this problem. It extracts and indexes content from uploaded documents, retrieves relevant passages for a user's question, and supplies those passages to a language model to generate a response. The application returns source metadata—such as the document ID, filename, and page—so users can inspect the underlying evidence.

The system uses a multilingual Sentence Transformer model for both document and query embeddings, Qdrant Cloud for vector storage and retrieval, FastAPI for the backend API, and Google Gemini as the primary hosted language model. An evidence-only fallback and optional local LLM providers are also supported by the implementation.

## Key capabilities

| Capability | Description |
|---|---|
| PDF and image upload | Accepts supported PDF and image inputs through the upload API, with filename, MIME type, size, and file-signature validation. |
| Text extraction and OCR | Extracts selectable PDF text and uses Tesseract OCR when scanned content needs recognition. Structured PDF row extraction is used to help preserve table content. |
| Multiple-document retrieval | Retrieves evidence across selected PDFs while applying patient and document filters. |
| Multilingual embeddings | Uses `paraphrase-multilingual-MiniLM-L12-v2` for 384-dimensional document and query embeddings. |
| Source attribution | Returns source metadata including `document_id`, `filename`, `page`, `score`, and retrieved text. |
| Follow-up questions | Supports optional conversation history through the `history` field. |
| Evidence fallback | Can display retrieved excerpts when an LLM provider is unavailable instead of pretending a generated answer was produced. |
| Explicit abstention | Returns a no-evidence response when the evidence is missing, irrelevant, or below the configured threshold. |
| Provider flexibility | Supports Gemini, optional Ollama and llama.cpp providers, and an evidence-only mode. |
| English, Hindi, and Kannada | Includes multilingual query handling and localized abstention behavior. |

## System architecture

The application has two connected workflows: **document ingestion** and **question answering**.

```mermaid
flowchart TB
    U[User] --> F[Frontend]
    F --> API[FastAPI backend]

    subgraph INGEST[Document ingestion - POST /upload-pdf]
        UP[PDF or image upload] --> VAL[Filename, MIME, size and file-signature validation]
        VAL --> EXT[PDF text and structured-row extraction]
        EXT --> OCR[Tesseract OCR fallback when needed]
        OCR --> CH[Section- and row-aware chunking]
        CH --> EMB[Multilingual 384-dimensional embeddings]
        EMB --> STORE[(Qdrant Cloud)]
    end

    subgraph QA[Question answering - POST /ask]
        Q[User question and optional history] --> GUARD[Patient, document, UUID and prompt guards]
        GUARD --> QE[Query embedding]
        QE --> RET[Patient- and document-scoped retrieval]
        RET --> CHECK[Relevance and entity validation]
        CHECK --> LLM[Gemini or configured local LLM]
        CHECK --> FALLBACK[Evidence-only fallback or abstention]
        LLM --> CIT[Page citation and source validation]
        FALLBACK --> CIT
        CIT --> RESP[Grounded response and source metadata]
    end

    API --> UP
    API --> Q
    STORE --> RET
    RESP --> F
```

## Processing workflow

### 1. Document ingestion — `POST /upload-pdf`

1. **Receive and validate the upload.** The FastAPI endpoint validates the filename, MIME type, file size, and file signature (magic bytes).
2. **Extract document content.** The PDF processor extracts selectable text and structured rows. Tesseract OCR is used as a fallback for scanned content.
3. **Create retrieval chunks.** The RAG pipeline uses section- and row-aware chunking to preserve useful context, including content from tables.
4. **Generate embeddings.** `paraphrase-multilingual-MiniLM-L12-v2` converts each chunk into a 384-dimensional vector.
5. **Store vectors and metadata.** Qdrant stores the vectors with metadata used for filtering and source attribution, including `patient_id`, `document_id`, filename, and page information. The collection uses 384-dimensional cosine vectors and keyword payload indexes for the relevant metadata fields.
6. **Save the uploaded file safely.** The backend uses collision-safe exclusive file creation and preserves the full document UUID in its storage naming.

### 2. Question answering — `POST /ask`

1. The API receives the question, patient workspace ID, optional document IDs, and optional conversation `history`.
2. The backend normalizes document UUIDs and applies patient/document scope and prompt-safety checks.
3. The question is embedded using the same multilingual Sentence Transformer model.
4. Qdrant retrieves relevant chunks using patient and selected-document filters. The current defaults are `TOP_K=6` and `MIN_SCORE=0.25`, with retrieval balanced across selected PDFs.
5. Relevance and entity checks help prevent unrelated evidence—for example, blood-pressure evidence—from being used to answer a blood-group question.
6. Relevant evidence is passed to Gemini or a configured local LLM. When generation is unavailable, the application can use the evidence-only fallback. When suitable evidence is absent, it abstains.
7. The backend validates page references against retrieved evidence and returns the answer mode and available source metadata to the frontend.

## Answer modes

The backend distinguishes successful generation, evidence-only fallback, insufficient evidence, and infrastructure failure. This distinction is important: an unavailable vector database is not the same as a document that does not contain the requested information.

| Mode | Condition | Response identifier | Behavior |
|---|---|---|---|
| **MODE A — Generated answer** | Relevant evidence is available and an LLM provider responds. | `generative` or `local_llm` (`MODE_A`) | Returns an answer grounded in retrieved evidence, with validated `[Page N]` citations and source metadata. |
| **MODE B — Evidence-only fallback** | Relevant evidence exists, but Gemini or the configured local LLM is unavailable (for example, quota, service, or connectivity errors). | `extracted_evidence` (`MODE_B`, `demo_fallback=true`) | Returns a clearly labelled evidence-only response with retrieved excerpts and filename/page attribution. It is not presented as an AI-generated answer. |
| **MODE C — No evidence / abstention** | Evidence is missing, unrelated, below `MIN_SCORE`, or the request is blocked by a safety guard. | `no_evidence` (`MODE_C`, `abstained=true`) | Returns an explicit localized abstention and no source list for unsupported evidence. |
| **MODE D — Retrieval or backend error** | Qdrant or a retrieval dependency fails. | HTTP `503` or `502` (`MODE_D`) | Reports an infrastructure/retrieval failure separately from a no-evidence response. |

## Technology stack

| Layer | Technology | Role |
|---|---|---|
| Backend API | Python, FastAPI | Upload, health, and question-answering endpoints |
| PDF processing | PyMuPDF and supporting PDF/image libraries | Page text and structured-row extraction |
| OCR | Tesseract | Text recognition for scanned pages or images |
| Embeddings | Sentence Transformers — `paraphrase-multilingual-MiniLM-L12-v2` | Multilingual 384-dimensional vectors |
| Vector database | Qdrant Cloud | Vector storage, metadata filtering, and semantic retrieval |
| Hosted LLM | Google Gemini | Context-grounded natural-language generation |
| Optional local LLMs | Ollama, llama.cpp | Alternative local inference providers |
| Frontend | HTML, CSS, JavaScript | Upload, chat, source inspection, and answer-mode display |
| Tests | Python `unittest`, FastAPI test client, Node.js syntax check | Offline guards, mocked API/retrieval checks, and static validation |

## Repository structure

```text
MED-RAG/
├── backend/
│   ├── main.py                         # FastAPI compatibility entry point
│   ├── main_resolved.py                # Active FastAPI application
│   ├── pdf_processor.py                # PDF processor compatibility exports
│   ├── pdf_processor_resolved.py       # PDF extraction and OCR implementation
│   ├── rag_pipeline.py                 # RAG compatibility exports
│   ├── rag_pipeline_integrated.py      # Active integrated RAG pipeline
│   ├── rag_pipeline_resolved.py       # Preserved earlier RAG implementation
│   ├── llm_provider.py                 # Gemini/local provider abstraction
│   ├── evaluate_rag.py                 # Evaluation utilities
│   ├── requirements.txt
│   ├── .env.example                    # Environment template; no real credentials
│   └── .gitignore
├── frontend/
│   ├── index.html
│   ├── index_integrated.html
│   ├── script.js
│   ├── script_integrated.js
│   ├── style.css
│   └── logo.png
├── tests/
│   ├── test_guards.py
│   ├── test_multi_pdf_retrieval.py
│   ├── run_tests.py                    # Optional live synthetic integration suite
│   ├── scan_secrets.py
│   └── requirements-tests.txt
├── BEGINNER_GUIDE.md
├── CHANGELOG.md
├── TEST_REPORT.md
├── .gitignore
└── README.md
```

The compatibility entry points in `main.py`, `pdf_processor.py`, and `rag_pipeline.py` import the active implementations. The frontend's integrated and compatibility files are maintained together in this branch.

## Getting started

### Prerequisites

- Python **3.10–3.12** (the project has been tested with Python 3.12).
- A Qdrant Cloud cluster and API key, or a compatible Qdrant deployment.
- A Google Gemini API key if using the hosted Gemini provider.
- Tesseract OCR installed and available on the system `PATH` for OCR functionality.
- Node.js is optional and is only needed for the frontend JavaScript syntax check.

**Install Tesseract**

- macOS: `brew install tesseract`
- Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y tesseract-ocr`
- Windows: install a Tesseract OCR build and add its installation directory to `PATH`, or set `TESSERACT_CMD` in `backend/.env`.

### 1. Clone the development branch

The integrated implementation described in this README is on the `development` branch.

```bash
git clone --branch development --single-branch https://github.com/MED-RAG-App/MED-RAG.git
cd MED-RAG
```

### 2. Create the Python environment and install dependencies

**macOS / Linux**

```bash
python3 -m venv backend/venv312
backend/venv312/bin/python -m pip install --upgrade pip
backend/venv312/bin/python -m pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
```

**Windows PowerShell**

```powershell
py -3.12 -m venv backend\venv312
backend\venv312\Scripts\python -m pip install --upgrade pip
backend\venv312\Scripts\python -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

### 3. Configure environment variables

Edit `backend/.env` locally. At minimum, configure the credentials and collection for your own environment:

```dotenv
QDRANT_URL=https://YOUR_QDRANT_CLUSTER_URL
QDRANT_API_KEY=YOUR_QDRANT_API_KEY
QDRANT_COLLECTION=medical_documents_test_v1
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

Use your actual values—do not copy the placeholders literally. The collection name above is an example dedicated test collection. Create/configure a separate collection for your own tests; **never run synthetic integration tests against a collection containing real or production documents**.

For OCR, set `TESSERACT_CMD` only when Tesseract is not discoverable from `PATH`. Provider-specific variables are described in [LLM provider configuration](#llm-provider-configuration).

> Keep `backend/.env` private. Do not commit it, paste its contents into issues, or include API keys in screenshots. Only the placeholder file `backend/.env.example` belongs in Git.

### 4. Start the backend

Run from the repository root.

**macOS / Linux**

```bash
backend/venv312/bin/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8001
```

**Windows PowerShell**

```powershell
backend\venv312\Scripts\python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8001
```

The health endpoint is available at `http://127.0.0.1:8001/health`.

### 5. Start the frontend

Open a second terminal at the repository root:

```bash
python3 -m http.server 5500 --directory frontend
```

For Windows, use `python -m http.server 5500 --directory frontend` if `python3` is not available.

Open **http://127.0.0.1:5500/index.html**. Confirm that the interface reports the API as connected before uploading a document.

## LLM provider configuration

Set `LLM_PROVIDER` in `backend/.env` to choose the answer-generation path:

| Value | Description |
|---|---|
| `auto` | Default provider strategy. Tries Gemini and can use a configured local provider if Gemini is unavailable; otherwise uses MODE B when relevant evidence is available. |
| `gemini` | Uses Google Gemini. If generation is unavailable, the application can return the evidence-only fallback. |
| `ollama` | Uses a locally running Ollama service configured through `OLLAMA_BASE_URL` and `OLLAMA_MODEL`. |
| `llama_cpp` | Uses a llama.cpp server through `LLAMACPP_SERVER_URL`, or an optional local GGUF model through `LLAMACPP_MODEL_PATH` and the corresponding optional dependency. |
| `evidence_only` | Skips LLM generation and uses MODE B when relevant evidence is retrieved. |

Optional local LLMs require a separately installed runtime and downloaded model. Their memory requirements and response speed vary by model size, quantization, and hardware; larger 7B–8B models can be unsuitable for memory-constrained laptops. The core embedding and evidence-only workflow does not require a local generative model.

## Testing and current verification status

### Offline tests

These tests use local test code and mocks; they do not require live Qdrant retrieval or Gemini generation.

**Guard checks**

```bash
backend/venv312/bin/python -B tests/test_guards.py
```

**Multi-PDF and API behavior tests**

```bash
backend/venv312/bin/python -B tests/test_multi_pdf_retrieval.py
```

**Python and JavaScript checks**

```bash
backend/venv312/bin/python -m py_compile \
  backend/main_resolved.py \
  backend/rag_pipeline_integrated.py \
  backend/pdf_processor_resolved.py \
  backend/llm_provider.py \
  tests/test_multi_pdf_retrieval.py

node --check frontend/script.js
node --check frontend/script_integrated.js
```

### Latest local verification recorded for this branch

| Check | Result | Notes |
|---|---|---|
| Backend compatibility imports | Passed | `main`, `pdf_processor`, and `rag_pipeline` imported from the backend directory. |
| Frontend syntax checks | Passed | Both `script.js` and `script_integrated.js` passed `node --check`. |
| Guard suite | Passed | All 40 checks passed, covering language handling, patient/query guards, prompt-injection cases, retry behavior, chunking, and citation cleanup. |
| Multi-PDF automated suite | 11 passed, 1 skipped | 12 tests ran. The skipped outpatient HbA1c page-4 regression requires an evaluation PDF that was not present in the working copy. |
| Live single-PDF workflow | Initial check passed | A synthetic PDF was uploaded to the dedicated test collection and a sample question returned an answer with filename/page attribution. |
| Live multi-PDF retrieval | **Pending** | Automated mocked tests pass, but a full live two-PDF upload-and-question-answering demonstration has not yet been verified. |
| Quantitative retrieval/answer evaluation | **Pending** | Precision, recall, F1, and clinical answer-quality metrics have not been established. |
| Local Ollama / llama.cpp inference | **Not verified** | Provider abstractions exist; live inference depends on separate runtime/model setup. |

The test output includes deliberately simulated Gemini quota/unavailability and Qdrant connection failures. Those logs are expected in tests that verify fallback and error handling; they are not evidence that the corresponding live services were tested successfully.

### Optional live synthetic integration suite

`tests/run_tests.py` exercises the running API using synthetic documents. Use a dedicated empty test collection configured in `backend/.env`, restart the backend after changing the collection, and verify `/health` before running the suite.

```bash
backend/venv312/bin/python -m pip install -r tests/requirements-tests.txt
backend/venv312/bin/python tests/run_tests.py --api http://127.0.0.1:8001 --suite all
```

**Safety requirement:** Do not run this suite against `medical_documents_integrated_v1` or any collection containing production or real patient documents. The integration tests upload synthetic files and write vectors to the active collection.

## Troubleshooting

| Symptom | Checks |
|---|---|
| Gemini `429` / `503` or unavailable | Check API quota, key, connectivity, and configured provider. With relevant retrieved evidence, the application can use a configured local provider or MODE B. For a predictable offline demonstration, set `LLM_PROVIDER=evidence_only`. |
| MODE D / HTTP `503` or `502` | Check Qdrant URL, API key, network connection, collection name, and backend logs. This mode indicates a retrieval/infrastructure problem, not simply missing evidence. |
| Tesseract not found | Run `tesseract --version`; install it or set `TESSERACT_CMD` in `backend/.env`. |
| Frontend cannot connect / CORS error | Serve the frontend over `http://127.0.0.1:5500` rather than opening the HTML as `file://`; confirm the backend is listening on `127.0.0.1:8001` and the configured CORS origin matches. |
| Empty or irrelevant answer | Confirm the correct patient workspace and selected document IDs, then inspect the returned source filename, page, score, and evidence text. A MODE C abstention is expected when no sufficiently relevant evidence is retrieved. |

## Known limitations and security considerations

- **No authentication layer:** `patient_id` is supplied by the client for workspace filtering. It is not proof of identity or authorization. Do not expose this application publicly or use it with real patient records without implementing server-side authentication, authorization, and appropriate privacy controls.
- **Source references are not clinical validation:** page-citation validation checks references against retrieved pages. It does not prove that every statement in a generated answer is clinically correct or fully entailed by the source.
- **Retrieval is not exhaustive:** a top-k retrieval limit and relevance threshold can omit information elsewhere in a long document or across a large document set. Users should inspect the original pages.
- **Evidence-only fallback is extractive:** MODE B presents retrieved excerpts in their source language; it does not guarantee cross-language translation or a complete summary.
- **OCR and tables:** extraction quality depends on scan quality and document layout. Complex tables, handwriting, low-resolution scans, and unusual formatting may reduce extraction quality.
- **Live multi-document validation remains pending:** automated mocked tests cover multi-document behavior, but the full live two-PDF demonstration still needs to be completed.
- **No clinical performance claim:** quantitative retrieval metrics and clinical answer-quality evaluation have not been completed. The system must not be treated as a medical authority.

## Demonstration scenario

The following is a **planned synthetic demonstration**, not a claim that the full live multi-PDF test has already passed. The sample evaluation PDFs are not included in the repository; use only synthetic, non-identifiable test documents.

1. Start the backend and frontend, then confirm that the health indicator reports a successful API connection.
2. Use a dedicated test collection and a synthetic workspace ID such as `demo_review_001`.
3. Upload two synthetic reports and confirm that both appear in the selected-document list.
4. Ask: **“What were the patient's HbA1c values and visit dates?”** Inspect that the response distinguishes the visits and cites the correct source document and page.
5. Ask the follow-up: **“How did it change compared to the earlier visit?”** Check that follow-up context is used and inspect the returned sources.
6. Ask an intentionally unanswerable question such as **“What is the patient's blood group?”** Repeat in Hindi and Kannada; verify MODE C abstention rather than an unrelated blood-pressure answer.
7. Set `LLM_PROVIDER=evidence_only`, restart the backend, and ask an answerable question. Verify that MODE B is visibly labelled and that each displayed excerpt retains its filename and page attribution.

## Disclaimer

MED-RAG is developed for academic and technical demonstration of retrieval and summarization over uploaded documents. It does not diagnose medical conditions, prescribe medication, recommend treatment, or replace medical professionals. Generated content may be incomplete or incorrect. Always consult the original document and a qualified healthcare professional for medical interpretation. Do not upload identifiable or confidential patient information to an unsecured deployment.

---

<div align="center">

**MED-RAG — Evidence-grounded medical document question answering**  
Developed as an academic project.

</div>
