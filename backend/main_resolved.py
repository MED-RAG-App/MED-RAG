
import logging
import os
import re
import unicodedata
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel, Field

from llm_provider import get_provider_status
from pdf_processor_resolved import (
    extract_text_from_pdf_bytes,
    extract_text_from_image_bytes,
)
from rag_pipeline_integrated import (
    COLLECTION,
    GeminiQuotaExceeded,
    RetrievalError,
    ask_question,
    delete_document,
    ensure_collection,
    index_pages,
    reindex_document,
)

load_dotenv(Path(__file__).resolve().parent / ".env")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("medrag.api")


# ============================================================
# CONFIGURATION
# ============================================================

MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE_MB", "15")) * 1024 * 1024
SAVE_UPLOADS = os.getenv("SAVE_UPLOADS", "true").lower() == "true"

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads")).resolve()
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "300"))

PATIENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}$"
)

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "webp"}

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
    "image/png",
    "image/jpeg",
    "image/webp",
}


# ============================================================
# APP LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_collection()
    yield


app = FastAPI(
    title="MED-RAG Secure Multilingual API",
    version="2.2.0",
    lifespan=lifespan,
)


# ============================================================
# CORS
# ============================================================

ALLOWED_ORIGINS = [
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

ALLOWED_ORIGINS += [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ============================================================
# ROOT AND HEALTH
# ============================================================

@app.get("/")
def root():
    return {"message": "MED-RAG API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "collection": COLLECTION,
        "llm": get_provider_status(),
    }


# ============================================================
# REQUEST MODEL
# ============================================================

class HistoryTurn(BaseModel):
    role: str = Field(min_length=1, max_length=16)
    content: str = Field(min_length=1, max_length=1000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    patient_id: str = Field(min_length=1, max_length=64)
    document_ids: List[str] = Field(default_factory=list, max_length=50)
    history: List[HistoryTurn] = Field(default_factory=list, max_length=10)


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate_patient_id(patient_id: str) -> str:
    patient_id = (patient_id or "").strip()

    if not PATIENT_RE.fullmatch(patient_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid patient_id. Use letters, numbers, underscore or hyphen (max 64).",
        )

    return patient_id


_EXISTING_UUID_RE = re.compile(
    r"(?:^|[_-])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
    r"|[_-][0-9a-fA-F]{12}$"
)


def clean_original_name(filename: str) -> str:
    raw = filename or ""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    name = Path(raw.replace("\\", "/")).name

    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    extension = Path(name).suffix.lower().lstrip(".")

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Supported files: PDF, PNG, JPG, JPEG and WEBP.",
        )

    return name


def safe_storage_name(original: str, document_id: str | None = None) -> str:
    """Return a sanitized storage filename, preserving an existing UUID or using full document UUID."""
    extension = Path(original).suffix.lower()
    stem = re.sub(
        r"[^A-Za-z0-9._-]",
        "_",
        Path(original).stem,
    )[:80] or "document"

    if _EXISTING_UUID_RE.search(stem):
        return f"{stem}{extension}"

    suffix = (document_id or "").strip().lower()
    if not UUID_RE.fullmatch(suffix):
        suffix = str(uuid.uuid4())

    return f"{stem}_{suffix}{extension}"


def _save_upload_bytes(
    upload_dir: Path,
    original_filename: str,
    file_bytes: bytes,
    document_id: str | None = None,
) -> Path:
    """Write uploaded bytes exclusively, disambiguating collisions safely."""
    candidate_name = safe_storage_name(original_filename, document_id=document_id)
    extension = Path(candidate_name).suffix.lower()
    base_stem = Path(candidate_name).stem

    for attempt in range(5):
        name = (
            candidate_name
            if attempt == 0
            else f"{base_stem[:67]}_{uuid.uuid4().hex[:12]}{extension}"
        )
        destination = (upload_dir / name).resolve()
        if destination.parent != upload_dir:
            raise ValueError("Path escape blocked.")

        created = False
        completed = False
        try:
            with destination.open("xb") as handle:
                created = True
                handle.write(file_bytes)
            completed = True
            return destination
        except FileExistsError:
            continue
        finally:
            if created and not completed and destination.exists():
                destination.unlink(missing_ok=True)

    raise FileExistsError("Could not allocate a unique upload filename.")


# ============================================================
# FILE UPLOAD
# ============================================================

@app.post("/upload-pdf")
async def upload_pdf(
    files: List[UploadFile] = File(...),
    patient_id: str = Form(...),
    replace_document_id: Optional[str] = Form(default=None),
):
    patient_id = validate_patient_id(patient_id)
    normalized_replace_id = None
    if replace_document_id:
        normalized_replace_id = replace_document_id.strip().lower()
        if not UUID_RE.fullmatch(normalized_replace_id):
            raise HTTPException(
                status_code=400,
                detail="Invalid replace_document_id.",
            )
        if len(files) != 1:
            raise HTTPException(
                status_code=400,
                detail="replace_document_id is only supported for single-file replacement.",
            )

    results = []

    for file in files:
        original_filename = file.filename or ""
        document_id = None

        try:
            original_filename = clean_original_name(original_filename)

            extension = Path(original_filename).suffix.lower().lstrip(".")

            if (
                file.content_type
                and file.content_type.lower() not in ALLOWED_CONTENT_TYPES
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid content type.",
                )

            file_bytes = await file.read(MAX_FILE_SIZE + 1)

            if not file_bytes:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is empty.",
                )

            if len(file_bytes) > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds the {MAX_FILE_SIZE // (1024 * 1024)} MB limit.",
                )

            # EXTRACT TEXT: PDF OR IMAGE

            if extension == "pdf":
                if not file_bytes.startswith(b"%PDF-"):
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid PDF file.",
                    )

                extraction = await run_in_threadpool(
                    extract_text_from_pdf_bytes,
                    file_bytes,
                )

            else:
                extraction = await run_in_threadpool(
                    extract_text_from_image_bytes,
                    file_bytes,
                )

            pages = extraction.get("pages", [])

            if not pages:
                raise HTTPException(
                    status_code=400,
                    detail="No pages or image text could be extracted.",
                )

            if len(pages) > MAX_PDF_PAGES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Document exceeds the {MAX_PDF_PAGES}-page limit.",
                )

            normalized_pages = []

            for page in pages:
                normalized_pages.append({
                    "page": int(page.get("page", 1)),
                    "text": unicodedata.normalize(
                        "NFC",
                        page.get("text", ""),
                    ).strip(),
                })

            if not any(page["text"] for page in normalized_pages):
                raise HTTPException(
                    status_code=400,
                    detail="No readable text was found, even after OCR.",
                )

            # CREATE DOCUMENT ID

            document_id = str(uuid.uuid4())

            # INDEX WITH PATIENT AND DOCUMENT IDENTIFIERS

            if normalized_replace_id:
                indexed = await run_in_threadpool(
                    reindex_document,
                    patient_id=patient_id,
                    old_document_id=normalized_replace_id,
                    new_document_id=document_id,
                    filename=original_filename,
                    pages=normalized_pages,
                )
            else:
                indexed = await run_in_threadpool(
                    index_pages,
                    patient_id=patient_id,
                    document_id=document_id,
                    filename=original_filename,
                    pages=normalized_pages,
                )

            # OPTIONAL LOCAL STORAGE

            saved = False
            storage_filename = None

            if SAVE_UPLOADS:
                try:
                    destination = _save_upload_bytes(
                        UPLOAD_DIR,
                        original_filename,
                        file_bytes,
                        document_id=document_id,
                    )
                    storage_filename = destination.name
                    saved = True

                except Exception:
                    log.exception("Could not save local upload copy.")

            results.append({
                "filename": original_filename,
                "original_filename": original_filename,
                "document_id": document_id,
                "patient_id": patient_id,
                "status": "success",
                "pages": len(normalized_pages),
                "chunks": indexed["chunks"],
                "ocr_used": extraction.get("ocr_used", False),
                "ocr_pages": extraction.get("ocr_pages", []),
                "average_ocr_confidence": extraction.get(
                    "average_ocr_confidence"
                ),
                "saved_locally": saved,
                "storage_filename": storage_filename,
            })

        except HTTPException as exc:
            if document_id:
                try:
                    await run_in_threadpool(
                        delete_document,
                        patient_id,
                        document_id,
                    )
                except Exception:
                    log.exception("Rollback failed.")

            results.append({
                "filename": original_filename,
                "status": "failed",
                "error": exc.detail,
            })

        except Exception:
            if document_id:
                try:
                    await run_in_threadpool(
                        delete_document,
                        patient_id,
                        document_id,
                    )
                except Exception:
                    log.exception("Rollback failed.")

            log.exception("Upload failed: %s", original_filename)

            results.append({
                "filename": original_filename,
                "status": "failed",
                "error": "Could not process or index this file.",
            })

        finally:
            await file.close()

    successful = sum(
        result["status"] == "success"
        for result in results
    )

    failed = len(results) - successful

    return {
        "total_files": len(results),
        "successful": successful,
        "failed": failed,
        "results": results,
        "message": "Batch document processing completed.",
    }


# ============================================================
# ASK QUESTION
# ============================================================

@app.post("/ask")
async def ask(request: AskRequest):
    patient_id = validate_patient_id(request.patient_id)
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    document_ids = []

    for raw_doc_id in request.document_ids:
        doc_id = (raw_doc_id or "").strip().lower()
        if not UUID_RE.fullmatch(doc_id):
            raise HTTPException(
                status_code=400,
                detail="Invalid document_id.",
            )

        document_ids.append(doc_id)

    if len(set(document_ids)) != len(document_ids):
        raise HTTPException(
            status_code=400,
            detail="Duplicate document IDs are not allowed.",
        )

    try:
        history_payload = [
            {"role": turn.role, "content": turn.content}
            for turn in request.history
        ]
        kwargs = {
            "question": question,
            "patient_id": patient_id,
            "document_ids": document_ids or None,
        }
        if history_payload:
            kwargs["history"] = history_payload
        return await run_in_threadpool(ask_question, **kwargs)

    except RetrievalError as exc:
        log.exception("Vector retrieval failed (MODE D)")
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Document retrieval service is unavailable. Please retry shortly.",
                "mode_code": "MODE_D",
                "error_type": "retrieval_error",
            },
        ) from exc

    except GeminiQuotaExceeded as exc:
        log.warning("Gemini quota exceeded for this request.")
        raise HTTPException(
            status_code=429,
            detail="The answer service quota is exhausted. Please wait and try again.",
        ) from exc

    except Exception as exc:
        log.exception("Question answering failed")

        raise HTTPException(
            status_code=502,
            detail={
                "message": "The answer service is temporarily unavailable. Please try again.",
                "mode_code": "MODE_D",
                "error_type": "backend_error",
            },
        ) from exc


# ============================================================
# CUSTOM OPENAPI
# ============================================================

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        routes=app.routes,
    )

    components = schema.get("components", {}).get("schemas", {})

    for component in components.values():
        properties = component.get("properties", {})

        for prop in properties.values():
            if prop.get("type") == "array":
                items = prop.get("items", {})

                if items.get("contentMediaType") == "application/octet-stream":
                    items.pop("contentMediaType", None)
                    items["format"] = "binary"

            elif (
                prop.get("type") == "string"
                and prop.get("contentMediaType") == "application/octet-stream"
            ):
                prop.pop("contentMediaType", None)
                prop["format"] = "binary"

    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi
