"""
Handles text extraction from PDF and DOCX files.
Includes RezJd watermark detection.
"""
import io
import pdfplumber
from docx import Document

from app import config

# Watermark string embedded in every RezJd-generated resume
REZJD_WATERMARK = "RezJd-Generated-Resume-v1"


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract all text from a PDF file (page-capped)."""
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        pages = pdf.pages
        if len(pages) > config.MAX_PDF_PAGES:
            raise ValueError(
                f"PDF has too many pages (maximum {config.MAX_PDF_PAGES})."
            )
        for page in pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract all text from a DOCX file."""
    doc = Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs).strip()


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Auto-detect file type and extract text."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif lower.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    elif lower.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore").strip()
    else:
        raise ValueError(f"Unsupported file type: {filename}")


def is_rezjd_generated(text: str) -> bool:
    """Return True if the extracted text contains the RezJd watermark."""
    return REZJD_WATERMARK in text
