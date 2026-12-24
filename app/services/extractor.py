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
            # Scaled to the font size: the fixed default glues the words of small,
            # tightly set lines together.
            page_text = page.extract_text(x_tolerance_ratio=0.15)
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract all text from a DOCX file, in reading order.

    Many resume templates lay content out in tables and put contact details in
    the page header, so both are read as well as plain paragraphs.
    """
    doc = Document(io.BytesIO(file_bytes))
    lines: list[str] = []

    def read(container) -> None:
        for block in container.iter_inner_content():
            if not hasattr(block, "rows"):
                if block.text.strip():
                    lines.append(block.text)
                continue
            for row in block.rows:
                # A merged cell is returned once per column it spans.
                cells = list({id(cell._tc): cell for cell in row.cells}.values())
                texts = [cell.text.strip() for cell in cells]
                if len([t for t in texts if t]) > 1 and not any("\n" in t for t in texts):
                    lines.append(" | ".join(t for t in texts if t))
                else:
                    for cell in cells:
                        read(cell)

    first = doc.sections[0] if doc.sections else None
    if first is not None:
        read(first.header)
        if first.different_first_page_header_footer:
            read(first.first_page_header)
    read(doc)
    if first is not None:
        read(first.footer)
    return "\n".join(lines).strip()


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


def extract_links(file_bytes: bytes, filename: str) -> list[str]:
    """Return hyperlink targets embedded in a PDF/DOCX (e.g. a "LinkedIn" label).

    Best-effort: any parsing problem returns an empty list.
    """
    lower = filename.lower()
    links: list[str] = []
    try:
        if lower.endswith(".pdf"):
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages[: config.MAX_PDF_PAGES]:
                    for link in page.hyperlinks or []:
                        uri = link.get("uri")
                        if isinstance(uri, str):
                            links.append(uri)
        elif lower.endswith(".docx"):
            doc = Document(io.BytesIO(file_bytes))
            for rel in doc.part.rels.values():
                if rel.is_external and "hyperlink" in rel.reltype:
                    links.append(rel.target_ref)
    except Exception:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for link in links:
        link = link.strip()
        if link.lower().startswith(("http://", "https://")) and link not in seen and len(link) <= 500:
            seen.add(link)
            out.append(link)
    return out[:50]


def is_rezjd_generated(text: str) -> bool:
    """Return True if the extracted text contains the RezJd watermark."""
    return REZJD_WATERMARK in text
