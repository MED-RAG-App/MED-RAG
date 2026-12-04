
import io
import logging
import os
import shutil
import unicodedata
from pathlib import Path
from io import BytesIO

import pymupdf
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pypdf import PdfReader

log = logging.getLogger("medrag.pdf")

MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "300"))

# Locate Tesseract automatically.
tesseract_path = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path


def _prepare_image(image):
    """Improve image readability before OCR."""
    image = image.convert("RGB")

    width, height = image.size
    image = image.resize(
        (width * 2, height * 2),
        Image.Resampling.LANCZOS,
    )

    image = ImageOps.grayscale(image)
    image = ImageEnhance.Contrast(image).enhance(1.8)
    image = image.filter(ImageFilter.SHARPEN)

    return image


def _ocr_image(image):
    """Extract text and estimate OCR confidence."""
    prepared = _prepare_image(image)
    config = "--oem 3 --psm 6"

    text = pytesseract.image_to_string(
        prepared,
        config=config,
    ).strip()

    data = pytesseract.image_to_data(
        prepared,
        config=config,
        output_type=pytesseract.Output.DICT,
    )

    confidences = []

    for value in data["conf"]:
        try:
            value = float(value)
            if value >= 0:
                confidences.append(value)
        except (ValueError, TypeError):
            continue

    confidence = (
        round(sum(confidences) / len(confidences), 2)
        if confidences
        else 0.0
    )

    return text, confidence


def extract_text_from_image_bytes(file_content):
    """Extract text from a PNG, JPG, JPEG or WEBP image."""
    try:
        with Image.open(io.BytesIO(file_content)) as image:
            text, confidence = _ocr_image(image)
    except Exception as exc:
        raise ValueError("The uploaded image could not be read.") from exc

    return {
        "text": text,
        "total_pages": 1,
        "ocr_used": True,
        "ocr_pages": [1],
        "average_ocr_confidence": confidence,
        "pages": [
            {
                "page": 1,
                "text": text,
                "ocr": True,
                "confidence": confidence,
            }
        ],
    }


def _extract_structured_page_text(page) -> str:
    """Reconstruct PDF page text preserving table rows and visual line order."""
    blocks = page.get_text("blocks") or []
    text_blocks = [
        b for b in blocks
        if len(b) >= 5 and isinstance(b[4], str) and b[4].strip()
    ]
    if not text_blocks:
        return page.get_text("text").strip()

    text_blocks.sort(key=lambda b: (round(float(b[1]), 1), round(float(b[0]), 1)))
    rows = []
    for block in text_blocks:
        y0 = float(block[1])
        cell_text = " ".join(block[4].split())
        if not cell_text:
            continue
        if rows and abs(y0 - rows[-1][0]) <= 4.0:
            rows[-1][1].append(cell_text)
        else:
            rows.append([y0, [cell_text]])

    reconstructed = "\n".join(" | ".join(cells) if len(cells) > 1 else cells[0] for _, cells in rows).strip()
    return reconstructed or page.get_text("text").strip()


def extract_text_from_pdf_bytes(file_content):
    """Extract native PDF text and OCR pages with little text."""

    if not isinstance(file_content, (bytes, bytearray)):
        raise TypeError("PDF content must be bytes.")

    if not file_content:
        raise ValueError("The uploaded PDF is empty.")

    if not file_content.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    try:
        reader = PdfReader(BytesIO(file_content), strict=False)

        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                ) from exc

            if not decrypted:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

        total_pages = len(reader.pages)

        if total_pages == 0:
            raise ValueError("The PDF has no pages.")

        if total_pages > MAX_PDF_PAGES:
            raise ValueError(
                f"The PDF exceeds the page limit of {MAX_PDF_PAGES}."
            )

        pdf = pymupdf.open(
            stream=file_content,
            filetype="pdf",
        )

        pages = []
        ocr_pages = []
        ocr_confidences = []

        try:
            for page_number, page in enumerate(pdf, start=1):
                native_text = _extract_structured_page_text(page)

                if len(native_text) >= 30:
                    text = native_text
                    used_ocr = False
                    confidence = None

                else:
                    pixmap = page.get_pixmap(
                        matrix=pymupdf.Matrix(2.5, 2.5),
                        alpha=False,
                    )

                    image_bytes = pixmap.tobytes("png")

                    with Image.open(io.BytesIO(image_bytes)) as image:
                        text, confidence = _ocr_image(image)

                    used_ocr = True
                    ocr_pages.append(page_number)
                    ocr_confidences.append(confidence)

                text = unicodedata.normalize("NFC", text)

                pages.append({
                    "page": page_number,
                    "text": text,
                    "ocr": used_ocr,
                    "confidence": confidence,
                })

        finally:
            pdf.close()

        extracted_text = "\n\n".join(
            page["text"]
            for page in pages
            if page["text"]
        ).strip()

        average_confidence = (
            round(
                sum(ocr_confidences) / len(ocr_confidences),
                2,
            )
            if ocr_confidences
            else 0.0
        )

        return {
            "text": extracted_text,
            "total_pages": len(pages),
            "ocr_used": bool(ocr_pages),
            "ocr_pages": ocr_pages,
            "average_ocr_confidence": average_confidence,
            "pages": pages,
        }

    except ValueError:
        raise
    except Exception as exc:
        log.warning("PDF extraction failed: %s", exc)
        raise ValueError(
            "The PDF is corrupted or could not be read."
        ) from exc


def extract_text_from_pdf(pdf_path: str) -> str:
    """Preserve the path-based PDF extraction interface."""
    path = Path(pdf_path)
    extraction = extract_text_from_pdf_bytes(path.read_bytes())
    return extraction["text"]


def process_pdf(pdf_content):
    """Compatibility function returning page-number/text dictionaries."""
    extraction = extract_text_from_pdf_bytes(pdf_content)

    return [
        {
            "page": page["page"],
            "text": page["text"],
        }
        for page in extraction["pages"]
    ]
