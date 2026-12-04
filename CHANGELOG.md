# Changelog

## 2026-11-06 — Clean handoff and integration review

Changes made only in the uploaded review copy; the user's original local folder was
not modified.

- Preserved the five merge-conflicted source files under `legacy_conflicts/`.
- Replaced active conventional backend entry points with small forwarders to the
  integrated implementation:
  - `backend/main.py` imports `app` from `main_resolved.py`.
  - `backend/pdf_processor.py` re-exports `pdf_processor_resolved.py`.
  - `backend/rag_pipeline.py` re-exports `rag_pipeline_integrated.py`.
- Set `frontend/index.html` and `frontend/script.js` to the integrated frontend copies.
- Updated `tests/run_tests.py`:
  - multipart upload field changed to `files`, matching the FastAPI endpoint.
  - helper reads document IDs from `results[0].document_id`.
  - upload validation accepts the endpoint's per-file failure response shape.
  - default API base URL changed to port 8001.
  - upload-success checks now verify the per-file `status`, not only HTTP 200.
- Updated `tests/test_guards.py` to import `rag_pipeline_integrated`, not the old
  conflicted `rag_pipeline`.
- Added `requests`, `reportlab` and `PyPDF2` to `tests/requirements-tests.txt`.
- Replaced the merge-conflicted README with setup, architecture, API, testing and
  limitations documentation.
- Added `backend/.env.example`; removed `backend/.env` and `backend/.env.backup`
  from this share copy. The user's original local credentials were not modified.
- Rewrote `REPLACE_FILES.txt` to document the clean handoff entry points.
- Removed `.git` metadata from this handoff copy to avoid carrying unresolved merge
  state into the delivered project. The original local repository remains untouched.

## Existing configuration confirmed

- Qdrant client timeout in `backend/rag_pipeline_integrated.py`: 120 seconds.
- Default collection: `medical_documents_integrated_v1`.
- Default embedding model: `paraphrase-multilingual-MiniLM-L12-v2`.
- Default Gemini model: `gemini-3.6-flash`.
