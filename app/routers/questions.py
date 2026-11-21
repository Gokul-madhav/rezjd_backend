import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app import config
from app.ai.engine import AIContext
from app.auth import AuthUser, get_current_user
from app.models import QuestionsRequest, QuestionsResponse
from app.rate_limit import user_rate_limit
from app.services.gpt_service import generate_questions

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/questions", tags=["questions"])


@router.post(
    "/",
    response_model=QuestionsResponse,
    dependencies=[Depends(user_rate_limit("gpt", config.RATE_LIMIT_GPT_PER_MINUTE))],
)
async def get_questions(
    payload: QuestionsRequest,
    user: AuthUser = Depends(get_current_user),
):
    """
    Generate targeted questions (with a reason for each) from the identified gaps.

    Authenticated and rate-limited, but not billed: analysis is the only
    credit-consuming step (unchanged from the original product flow).
    """
    if not payload.gaps:
        raise HTTPException(status_code=400, detail="No gaps provided.")
    try:
        return await asyncio.to_thread(
            generate_questions, payload.gaps, payload.resume_text, payload.jd_text,
            AIContext(uid=user.uid, workflow_id=payload.operation_id),
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Question generation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Question generation is temporarily unavailable.",
        )
