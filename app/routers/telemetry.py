"""Server-side telemetry.

The browser no longer writes analytics directly to the Realtime Database.
Public visits are rate-limited; all other events require a verified token, so
UIDs and email addresses cannot be spoofed.
"""
import logging
from typing import Any, Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app import config
from app.auth import AuthUser, get_current_user
from app.deps import get_store_dep
from app.rate_limit import public_rate_limit, user_rate_limit
from app.services.store import AppStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/telemetry", tags=["telemetry"])

_ALLOWED_EVENTS = {
    "Resume Generated",
    "Download PDF",
    "Download LaTeX",
    "Copy LaTeX",
}

_visit_rate_limit = public_rate_limit(
    "telemetry_visit", config.RATE_LIMIT_TELEMETRY_PER_MINUTE
)
_event_rate_limit = user_rate_limit(
    "telemetry_event", config.RATE_LIMIT_TELEMETRY_PER_MINUTE
)


class VisitRequest(BaseModel):
    path: str = Field(default="/", max_length=120)


class EventRequest(BaseModel):
    event: str = Field(..., min_length=1, max_length=80)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LoginRequest(BaseModel):
    is_new_user: bool = False


class OkResponse(BaseModel):
    ok: bool


@router.post(
    "/visit",
    response_model=OkResponse,
    dependencies=[Depends(_visit_rate_limit)],
)
async def track_visit(
    payload: VisitRequest,
    request: Request,
    store: AppStore = Depends(get_store_dep),
):
    """Record an anonymous page visit.  Never stores auth data."""
    try:
        store.record_visit(
            user_agent=request.headers.get("user-agent", ""),
            path=payload.path,
        )
    except Exception:
        logger.warning("Visit telemetry write failed", exc_info=True)
        return OkResponse(ok=False)
    return OkResponse(ok=True)


@router.post(
    "/event",
    response_model=OkResponse,
    dependencies=[Depends(_event_rate_limit)],
)
async def track_event(
    payload: EventRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
):
    if payload.event not in _ALLOWED_EVENTS:
        return OkResponse(ok=False)
    try:
        store.record_event(payload.event, payload.metadata)
    except Exception:
        logger.warning("Event telemetry write failed", exc_info=True)
        return OkResponse(ok=False)
    return OkResponse(ok=True)


@router.post(
    "/login",
    response_model=OkResponse,
    dependencies=[Depends(_event_rate_limit)],
)
async def track_login(
    payload: LoginRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
):
    try:
        store.record_login(user.uid, user.email, payload.is_new_user)
    except Exception:
        logger.warning("Login telemetry write failed", exc_info=True)
        return OkResponse(ok=False)
    return OkResponse(ok=True)


@router.post(
    "/resume",
    response_model=OkResponse,
    dependencies=[Depends(_event_rate_limit)],
)
async def track_resume(
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
):
    try:
        store.record_resume_generated(user.uid)
    except Exception:
        logger.warning("Resume telemetry write failed", exc_info=True)
        return OkResponse(ok=False)
    return OkResponse(ok=True)
