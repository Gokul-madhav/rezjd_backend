import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app import config
from app.auth import AuthUser, get_current_user
from app.models import SuggestionsRequest, SuggestionsResponse
from app.rate_limit import user_rate_limit
from app.services.gpt_service import generate_suggestions

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/suggestions", tags=["suggestions"])


@router.post(
    "/",
    response_model=SuggestionsResponse,
    dependencies=[Depends(user_rate_limit("gpt", config.RATE_LIMIT_GPT_PER_MINUTE))],
)
async def get_suggestions(
    payload: SuggestionsRequest,
    user: AuthUser = Depends(get_current_user),
):
    """Generate resume improvement suggestions from Q&A answers."""
    if not payload.qa_pairs:
        raise HTTPException(status_code=400, detail="No Q&A pairs provided.")
    try:
        return await asyncio.to_thread(
            generate_suggestions,
            payload.resume_text,
            payload.jd_text,
            payload.qa_pairs,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Suggestion generation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Suggestion generation is temporarily unavailable.",
        )
