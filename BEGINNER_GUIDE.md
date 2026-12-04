# MED-RAG Beginner Guide

This guide explains the integrated project in plain language.

## 1. What MED-RAG does

MED-RAG lets a user upload a medical PDF or image and ask questions about the
information inside those uploaded documents. It uses Retrieval-Augmented Generation
(RAG): it first searches the uploaded documents for relevant text, then sends that
text to Gemini so the answer can be based on the retrieved evidence.

It is a document question-answering and summarization demo, not a medical diagnosis
or treatment tool.

## 2. The main files

| File | Responsibility |
|---|---|
| `backend/main.py` | Simple launch entry point; imports the FastAPI app. |
| `backend/main_resolved.py` | Receives uploads and questions through HTTP endpoints. |
| `backend/pdf_processor_resolved.py` | Extracts PDF text and runs OCR when a page has too little native text; OCRs uploaded images. |
| `backend/rag_pipeline_integrated.py` | Chunks text, creates embeddings, stores/searches Qdrant, calls Gemini and prepares citations. |
| `frontend/index.html` | Page structure and controls. |
| `frontend/script.js` | Handles uploads, selected documents, questions and answers. |
| `frontend/style.css` | Visual styling. |
| `tests/test_guards.py` | Offline checks for guard and text-processing helper functions. |
| `tests/run_tests.py` | Live API checks that require external services. |
| `legacy_conflicts/` | Preserved copies of the old conflicted files; not used by the running app. |

## 3. What happens when a document is uploaded?

1. The browser collects the patient ID and selected PDF/image files.
2. JavaScript sends a multipart HTTP request to `POST /upload-pdf`.
3. FastAPI validates the patient ID, filename, file extension, content type and size.
4. `pdf_processor_resolved.py` extracts text:
   - For PDFs, it first tries native PDF text extraction.
   - If a PDF page has fewer than 30 characters of native text, it renders the page and applies Tesseract OCR.
   - For a standalone image, it applies OCR.
5. The RAG pipeline splits extracted text into chunks. The defaults are 70 words per chunk and 15 words of overlap.
6. Sentence Transformers converts each chunk into a 384-dimensional multilingual vector.
7. Qdrant stores the vector and metadata: patient ID, document ID, filename, page, chunk index and text.
8. The API returns a per-file result. Check `results[].status`; HTTP 200 can still contain failed files.

## 4. What happens when a question is asked?

1. The browser sends the question, patient ID and selected document IDs to `POST /ask`.
2. The backend validates the patient ID and document IDs.
3. The RAG pipeline detects whether the question is in English, Hindi or Kannada.
4. It embeds the question using the same embedding model.
5. Qdrant searches for similar chunks. The query filter requires the same patient ID and, when supplied, one of the selected document IDs.
6. The retrieved chunks are sent to Gemini with instructions to answer only from the supplied context and cite page numbers.
7. The backend validates cited page numbers against the pages retrieved and returns the answer and source metadata.
8. The frontend displays the answer and sources.

## 5. Important technical terms

- **RAG:** Retrieval-Augmented Generation. Retrieve relevant text first, then generate an answer from it.
- **Chunk:** A smaller piece of a long document. Chunking helps search find the relevant passage.
- **Embedding:** A numeric vector representing text meaning. Similar meanings can have nearby vectors.
- **Vector database:** Qdrant stores and searches the embedding vectors.
- **OCR:** Optical Character Recognition. It converts text visible in an image into machine-readable text.
- **Metadata:** Extra information stored with a chunk, such as patient ID, document ID and page number.
- **Abstention:** The system declines to answer when it does not retrieve sufficient evidence.

## 6. What the security filters do — and do not do

The retrieval query filters by `patient_id` and optionally by `document_id`. It also
checks returned hits again to ensure the patient ID matches. The question guard looks
for some explicit references to a different patient and for prompt-injection phrases.

However, the patient ID is entered by the client. This project snapshot has no login,
authentication or identity verification. A person who can call the API and knows
another patient's ID could potentially query that patient's records. Do not describe
this demo as production-secure or use real patient records.

## 7. How to run

Follow `README.md` for installation and the two terminal commands. The backend runs
on port 8001; the frontend is served on port 5500.

## 8. How to explain the project in a presentation

A concise explanation:

"MED-RAG is a medical document question-answering prototype. When a PDF or image is
uploaded, the backend extracts text and uses OCR for scanned content. It splits the
text into overlapping chunks, converts them into multilingual embeddings and stores
them in Qdrant with patient, document and page metadata. When a question is asked,
the system searches only the requested patient/document scope, sends the retrieved
evidence to Gemini and returns an answer with page-source information. The system is
intended for document retrieval and summarization, not diagnosis or treatment."

Be clear that live cloud integration and full security testing must be demonstrated
with current test results before claiming those features are verified.
