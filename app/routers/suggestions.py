from fastapi import APIRouter, HTTPException
from app.models import SuggestionsRequest, SuggestionsResponse
from app.services.gpt_service import generate_suggestions

router = APIRouter(prefix="/suggestions", tags=["suggestions"])


@router.post("/", response_model=SuggestionsResponse)
async def get_suggestions(payload: SuggestionsRequest):
    """
    Generate resume improvement suggestions based on Q&A answers.
    """
    if not payload.qa_pairs:
        raise HTTPException(status_code=400, detail="No Q&A pairs provided.")
    try:
        result = generate_suggestions(
            payload.resume_text, payload.jd_text, payload.qa_pairs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Suggestion generation failed: {str(e)}")
    return result
