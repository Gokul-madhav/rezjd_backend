from fastapi import APIRouter, HTTPException
from app.models import QuestionsRequest, QuestionsResponse
from app.services.gpt_service import generate_questions

router = APIRouter(prefix="/questions", tags=["questions"])


@router.post("/", response_model=QuestionsResponse)
async def get_questions(payload: QuestionsRequest):
    """
    Generate 3-10 targeted questions based on identified gaps.
    """
    if not payload.gaps:
        raise HTTPException(status_code=400, detail="No gaps provided.")
    try:
        result = generate_questions(
            payload.gaps, payload.resume_text, payload.jd_text
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Question generation failed: {str(e)}")
    return result
