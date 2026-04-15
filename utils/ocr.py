"""
ocr.py — Extract raw text from uploaded files.

Supported input types
---------------------
  • Plain text  (.txt)
  • PDF         (.pdf)  — via pdfplumber (text layer) with pytesseract fallback for scanned pages
  • Images      (.png / .jpg / .jpeg / .tiff / .bmp / .webp) — via pytesseract

pytesseract is an optional dependency; if it is not installed, image/scanned-PDF
paths fall back gracefully with a helpful message.
"""

import io
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional imports — we wrap them so the app still loads even if they are
# missing (users get a clear error only when they actually upload that type).
# ---------------------------------------------------------------------------

try:
    import pytesseract
    from PIL import Image as PILImage
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    logger.info("pytesseract / Pillow not found — OCR on images disabled.")

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logger.info("pdfplumber not found — PDF extraction disabled.")

try:
    import fitz  # PyMuPDF — used to render PDF pages for pytesseract fallback
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Given raw file bytes and a filename, return extracted text.

    Parameters
    ----------
    file_bytes : raw bytes of the uploaded file
    filename   : original filename (used to detect file type)

    Returns
    -------
    Extracted text as a single string, or raises ValueError on failure.
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".txt":
        return _from_text(file_bytes)

    if suffix == ".pdf":
        return _from_pdf(file_bytes)

    if suffix in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}:
        return _from_image(file_bytes)

    raise ValueError(
        f"Unsupported file type '{suffix}'. "
        "Please upload a PDF, image (PNG/JPG), or plain-text file."
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _from_text(file_bytes: bytes) -> str:
    """Decode plain-text bytes."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode text file — unknown encoding.")


def _from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a PDF.
    Strategy:
      1. Use pdfplumber to grab the text layer (fast, accurate for digital PDFs).
      2. For pages with no text (scanned), fall back to pytesseract via PyMuPDF.
    """
    if not PDFPLUMBER_AVAILABLE:
        raise RuntimeError(
            "pdfplumber is not installed. Run: pip install pdfplumber"
        )

    pages_text = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""

            # If the text layer is empty / very short, try OCR on the page image
            if len(text.strip()) < 20:
                text = _ocr_pdf_page(file_bytes, page_num - 1) or text

            pages_text.append(text)

    result = "\n\n".join(pages_text).strip()

    if not result:
        raise ValueError(
            "Could not extract any text from the PDF. "
            "If it is a scanned document, ensure pytesseract is installed."
        )

    return result


def _ocr_pdf_page(pdf_bytes: bytes, page_index: int) -> str:
    """Render a single PDF page as an image and run pytesseract on it."""
    if not PYMUPDF_AVAILABLE:
        logger.warning("PyMuPDF not available — cannot OCR scanned PDF pages.")
        return ""
    if not TESSERACT_AVAILABLE:
        logger.warning("pytesseract not available — cannot OCR scanned PDF pages.")
        return ""

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc.load_page(page_index)
    # Render at 300 DPI for good OCR accuracy
    mat = fitz.Matrix(300 / 72, 300 / 72)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    doc.close()

    img = PILImage.open(io.BytesIO(img_bytes))
    return pytesseract.image_to_string(img, lang="eng")


def _from_image(file_bytes: bytes) -> str:
    """Run pytesseract on an uploaded image file."""
    if not TESSERACT_AVAILABLE:
        raise RuntimeError(
            "pytesseract / Pillow are not installed. "
            "Run: pip install pytesseract Pillow\n"
            "Also install Tesseract-OCR on your system: "
            "https://github.com/tesseract-ocr/tesseract"
        )

    img = PILImage.open(io.BytesIO(file_bytes))
    text = pytesseract.image_to_string(img, lang="eng")

    if not text.strip():
        raise ValueError(
            "Tesseract could not read any text from the image. "
            "Please ensure the image is clear and well-lit."
        )

    return text
