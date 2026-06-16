import asyncio
from fastapi import APIRouter, HTTPException
from app.models import (
    GenerateResumeRequest,
    GenerateResumeResponse,
)
from app.services.gpt_service import generate_latex_resume, calculate_updated_scores
from app.services.templates import list_templates

router = APIRouter(prefix="/resume", tags=["resume"])


@router.get("/templates")
def get_templates():
    """Return list of all available resume templates."""
    return list_templates()


@router.post("/generate", response_model=GenerateResumeResponse)
async def generate_resume(payload: GenerateResumeRequest):
    """
    Generate LaTeX source + updated ATS/match scores in parallel.
    Both calls hit GPT concurrently to keep latency low.
    """
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is empty.")

    try:
        latex_task = asyncio.to_thread(
            generate_latex_resume,
            payload.resume_text,
            payload.accepted_suggestions,
            payload.template_id,
            payload.preferred_pages,
        )
        scores_task = asyncio.to_thread(
            calculate_updated_scores,
            payload.resume_text,
            payload.jd_text,
            payload.accepted_suggestions,
        )
        latex, scores = await asyncio.gather(latex_task, scores_task)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resume generation failed: {str(e)}")

    return GenerateResumeResponse(
        latex_source=latex,
        updated_ats_score=scores["updated_ats_score"],
        updated_match_score=scores["updated_match_score"],
    )
