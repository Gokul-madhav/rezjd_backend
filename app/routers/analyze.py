from fastapi import APIRouter, HTTPException
from app.models import AnalyzeRequest, AnalyzeResponse
from app.services.gpt_service import analyze_resume_jd

router = APIRouter(prefix="/analyze", tags=["analyze"])


@router.post("/", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest):
    """
    Compare resume and JD.
    Returns ATS score, match score, gaps, and summaries.
    """
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is empty.")
    if not payload.jd_text.strip():
        raise HTTPException(status_code=400, detail="jd_text is empty.")
    try:
        result = analyze_resume_jd(
            payload.resume_text,
            payload.jd_text,
            payload.is_rezjd_generated,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    return result
