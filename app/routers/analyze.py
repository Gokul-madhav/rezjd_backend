import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app import config
from app.ai.engine import AIContext
from app.auth import AuthUser, get_current_user
from app.deps import get_store_dep
from app.models import AnalyzeRequest, AnalyzeResponse
from app.rate_limit import user_rate_limit
from app.services.gpt_service import analyze_resume_jd, precheck_inputs
from app.services.store import (
    AppStore,
    InsufficientBalance,
    InvalidOperationId,
    OperationInFlight,
    input_fingerprint,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analyze", tags=["analyze"])


@router.post(
    "/",
    response_model=AnalyzeResponse,
    dependencies=[Depends(user_rate_limit("gpt", config.RATE_LIMIT_GPT_PER_MINUTE))],
)
async def analyze(
    payload: AnalyzeRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
):
    """
    Compare resume and JD.  This is the only billable step.

    Order of operations:
    1. validate the request for free (no credit is reserved for unusable input);
    2. reserve the credit under an idempotency key;
    3. run the analysis; refund on any failure;
    4. mark the operation complete with its result, so a retry replays the
       stored result instead of charging or calling the model again.
    """
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is empty.")
    if not payload.jd_text.strip():
        raise HTTPException(status_code=400, detail="jd_text is empty.")
    # Raises 422 for inputs that are obviously not a resume / job description.
    precheck_inputs(payload.resume_text, payload.jd_text)

    try:
        operation = await asyncio.to_thread(
            store.begin_operation,
            user.uid,
            payload.operation_id,
            kind="analysis",
            cost=1,
            # Ties the follow-up steps to these documents (see app/ai_access.py).
            metadata={"input": input_fingerprint(payload.resume_text, payload.jd_text)},
        )
    except InvalidOperationId as exc:
        raise HTTPException(status_code=400, detail="Invalid operation id.") from exc
    except InsufficientBalance as exc:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="You don't have enough credits or an active subscription.",
        ) from exc
    except OperationInFlight as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This analysis is already running. Please wait.",
        ) from exc

    # A completed operation is replayed from its cached result: no new charge.
    if operation.status == "completed" and operation.result:
        try:
            return AnalyzeResponse(**operation.result)
        except Exception:
            # Cached payload is unusable; re-running is unsafe because the
            # operation is already completed. Report a conflict.
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This analysis has already been completed.",
            )

    ctx = AIContext(uid=user.uid, workflow_id=operation.operation_id)
    try:
        result = await asyncio.to_thread(
            analyze_resume_jd,
            payload.resume_text,
            payload.jd_text,
            payload.is_rezjd_generated,
            ctx,
        )
    except asyncio.CancelledError:
        # The server is shutting down. A hard crash never gets here; the store
        # refunds those once the operation lease runs out.
        await asyncio.shield(asyncio.to_thread(
            store.reverse_operation, user.uid, operation.operation_id, "interrupted"
        ))
        raise
    except HTTPException:
        await asyncio.to_thread(
            store.reverse_operation, user.uid, operation.operation_id, "validation_failed"
        )
        raise
    except Exception:
        await asyncio.to_thread(
            store.reverse_operation, user.uid, operation.operation_id, "provider_error"
        )
        logger.exception("Analysis failed for operation %s", operation.operation_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The analysis service is temporarily unavailable. You were not charged.",
        )

    try:
        await asyncio.to_thread(
            store.complete_operation, user.uid, operation.operation_id, result.model_dump()
        )
    except Exception:
        # The result is valid even if we cannot persist the completion marker;
        # the operation will expire and be refunded, never double-charged.
        logger.exception("Could not persist completion for %s", operation.operation_id)

    return result
