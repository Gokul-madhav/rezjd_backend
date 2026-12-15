import asyncio
import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from app import config
from app.rate_limit import public_rate_limit
from app.services.extractor import extract_links, extract_text, is_rezjd_generated
from app.services.upload_security import (
    UploadValidationError,
    sanitize_filename,
    validate_upload_content,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/upload", tags=["upload"])

_upload_rate_limit = public_rate_limit("upload", config.RATE_LIMIT_UPLOAD_PER_MINUTE)


async def _read_and_validate(file: UploadFile) -> tuple[str, bytes]:
    filename = sanitize_filename(file.filename)
    try:
        data = await file.read(config.MAX_UPLOAD_BYTES + 1)
    except Exception as exc:
        logger.info("Upload read failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=400, detail="Could not read the uploaded file.") from exc
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                "File is too large. Maximum size is "
                f"{config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
            ),
        )
    try:
        await asyncio.to_thread(validate_upload_content, filename, data)
    except UploadValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return filename, data


def _extract(filename: str, data: bytes) -> str:
    try:
        return extract_text(data, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        # File names usually contain the person's name, so only the type is logged.
        logger.exception("Text extraction failed (%s)", filename.rsplit(".", 1)[-1][:8])
        raise HTTPException(
            status_code=422,
            detail="Could not read the contents of this file. Please try another file.",
        )


def _bounded(text: str) -> tuple[str, bool]:
    if len(text) <= config.MAX_TEXT_CHARS:
        return text, False
    return text[: config.MAX_TEXT_CHARS], True


@router.post("/resume", dependencies=[Depends(_upload_rate_limit)])
async def upload_resume(file: UploadFile = File(...)):
    """Upload a resume (PDF, DOCX, or TXT) and return extracted text."""
    filename, data = await _read_and_validate(file)
    text = await asyncio.to_thread(_extract, filename, data)
    if not text:
        raise HTTPException(
            status_code=422, detail="Could not extract text from the file."
        )
    text, truncated = _bounded(text)
    return {
        "filename": filename,
        "text": text,
        "truncated": truncated,
        "is_rezjd_generated": is_rezjd_generated(text),
        "links": await asyncio.to_thread(extract_links, data, filename),
    }


@router.post("/jd", dependencies=[Depends(_upload_rate_limit)])
async def upload_jd(file: UploadFile = File(...)):
    """Upload a job description (PDF, DOCX, or TXT) and return extracted text."""
    filename, data = await _read_and_validate(file)
    text = await asyncio.to_thread(_extract, filename, data)
    if not text:
        raise HTTPException(
            status_code=422, detail="Could not extract text from the file."
        )
    text, truncated = _bounded(text)
    return {"filename": filename, "text": text, "truncated": truncated}


class JDTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=config.MAX_TEXT_CHARS)


@router.post("/jd-text", dependencies=[Depends(_upload_rate_limit)])
async def upload_jd_text(payload: JDTextRequest):
    """Accept a pasted job description (no file extraction needed)."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Job description is empty.")
    return {"filename": "pasted-jd.txt", "text": text, "truncated": False}
