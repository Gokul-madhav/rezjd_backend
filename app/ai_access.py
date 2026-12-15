"""HTTP-side checks that an AI call is paid for and within its limits."""
from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import HTTPException, status

from app.services.store import (
    AnalysisRequired,
    AppStore,
    UsageLimitReached,
    input_fingerprint,
)


def limit_reached(exc: UsageLimitReached) -> HTTPException:
    return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc))


async def require_paid_step(
    store: AppStore,
    uid: str,
    operation_id: Optional[str],
    step: str,
    resume_text: str,
    jd_text: str,
) -> None:
    """Allow one follow-up step of a paid analysis, or raise 402 / 429."""
    try:
        await asyncio.to_thread(
            store.use_follow_up, uid, operation_id, step, input_fingerprint(resume_text, jd_text)
        )
    except AnalysisRequired as exc:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="This step needs a completed analysis of the same resume and job "
                   "description. Please run the analysis first.",
        ) from exc
    except UsageLimitReached as exc:
        raise limit_reached(exc) from exc
