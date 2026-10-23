"""Upload validation helpers.

Extensions alone are never trusted.  Files are size-capped, extension-checked
and content-sniffed before they reach pdfplumber/python-docx.
"""
from __future__ import annotations

import io
import re
import zipfile

from app import config

ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")
_EXTENSION_KIND = {".pdf": "pdf", ".docx": "docx", ".txt": "text"}
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class UploadValidationError(ValueError):
    """Expected, client-safe upload failure."""


def sanitize_filename(filename: str | None) -> str:
    raw = (filename or "").replace("\\", "/").split("/")[-1]
    cleaned = _CONTROL_CHARS.sub("", raw).strip()
    cleaned = cleaned[:200]
    return cleaned or "upload"


def _extension(filename: str) -> str:
    lower = filename.lower()
    for ext in ALLOWED_EXTENSIONS:
        if lower.endswith(ext):
            return ext
    return ""


def validate_upload_content(filename: str, content: bytes) -> str:
    """Validate and return the detected kind: ``pdf``, ``docx`` or ``text``."""
    if not content:
        raise UploadValidationError("The uploaded file is empty.")
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise UploadValidationError(
            f"File is too large. Maximum size is "
            f"{config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    ext = _extension(filename)
    if not ext:
        raise UploadValidationError(
            "Unsupported file type. Please upload a PDF, DOCX or TXT file."
        )

    if ext == ".pdf":
        if not content.lstrip().startswith(b"%PDF-"):
            raise UploadValidationError("The file is not a valid PDF.")
        return "pdf"

    if ext == ".docx":
        if not content.startswith(b"PK\x03\x04"):
            raise UploadValidationError("The file is not a valid DOCX document.")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                entries = archive.infolist()
                if len(entries) > 2_000:
                    raise UploadValidationError(
                        "The file is not a valid DOCX document."
                    )
                uncompressed = sum(max(0, info.file_size) for info in entries)
                if uncompressed > config.MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise UploadValidationError(
                        "The document expands to an unsafe size."
                    )
                names = set(archive.namelist())
                if "word/document.xml" not in names:
                    raise UploadValidationError(
                        "The file is not a valid DOCX document."
                    )
        except (zipfile.BadZipFile, RuntimeError) as exc:
            raise UploadValidationError(
                "The file is not a valid DOCX document."
            ) from exc
        return "docx"

    # Plain text: reject binary-looking payloads and require valid UTF-8.
    if b"\x00" in content:
        raise UploadValidationError("The text file contains binary data.")
    try:
        content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UploadValidationError(
            "The text file must be UTF-8 encoded."
        ) from exc
    return "text"
