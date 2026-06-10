from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.extractor import extract_text, is_rezjd_generated

router = APIRouter(prefix="/upload", tags=["upload"])


@router.post("/resume")
async def upload_resume(file: UploadFile = File(...)):
    """Upload a resume (PDF, DOCX, or TXT) and return extracted text."""
    content = await file.read()
    try:
        text = extract_text(content, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not text:
        raise HTTPException(status_code=422, detail="Could not extract text from the file.")
    return {
        "filename": file.filename,
        "text": text,
        "is_rezjd_generated": is_rezjd_generated(text),
    }


@router.post("/jd")
async def upload_jd(file: UploadFile = File(...)):
    """Upload a job description (PDF, DOCX, or TXT) and return extracted text."""
    content = await file.read()
    try:
        text = extract_text(content, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not text:
        raise HTTPException(status_code=422, detail="Could not extract text from the file.")
    return {"filename": file.filename, "text": text}


@router.post("/jd-text")
async def submit_jd_text(payload: dict):
    """Accept raw JD text directly (when user pastes instead of uploading)."""
    text = payload.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided.")
    return {"text": text}
