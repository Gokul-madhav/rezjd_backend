import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app import config
from app.ai.engine import AIContext
from app.ai_access import require_paid_step
from app.auth import AuthUser, get_current_user
from app.deps import get_store_dep
from app.models import QuestionsRequest, QuestionsResponse
from app.rate_limit import user_rate_limit
from app.services.gpt_service import generate_questions
from app.services.store import AppStore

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
    store: AppStore = Depends(get_store_dep),
):
    """
    Generate targeted questions (with a reason for each) from the identified gaps.

    Not billed on its own: it is part of the paid analysis named by
    ``operation_id``, which must have been run on the same documents.
    """
    if not payload.gaps:
        raise HTTPException(status_code=400, detail="No gaps provided.")
    await require_paid_step(
        store, user.uid, payload.operation_id, "questions", payload.resume_text, payload.jd_text
    )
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
