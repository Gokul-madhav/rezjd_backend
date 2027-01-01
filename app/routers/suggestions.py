"""Resume enhancement suggestions: generation, regeneration and approval."""
import asyncio
import logging
from typing import List, Literal, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app import config
from app.ai.engine import AIContext, AITaskDisabled, get_settings
from app.ai_access import require_paid_step
from app.auth import AuthUser, get_current_user
from app.db.models import User
from app.deps import (
    get_current_db_user,
    get_db,
    get_optional_db,
    get_or_create_db_user,
    get_store_dep,
)
from app.models import Suggestion, SuggestionsRequest, SuggestionsResponse
from app.rate_limit import user_rate_limit
from app.ai.style import stated_facts
from app.services import suggestions as suggestion_service
from app.services.gpt_service import REWRITE_STYLES, generate_suggestions, rewrite_sentence
from app.services.store import AppStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/suggestions", tags=["suggestions"])
_gpt_limit = Depends(user_rate_limit("gpt", config.RATE_LIMIT_GPT_PER_MINUTE))


@router.post("/", response_model=SuggestionsResponse, dependencies=[_gpt_limit])
async def get_suggestions(
    payload: SuggestionsRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
    db: Optional[Session] = Depends(get_optional_db),
):
    """Generate sentence rewrites, grounded additions and structural suggestions.

    Every suggestion starts ``pending`` (or ``needs_clarification``); nothing
    is applied until the user accepts it. When the database is available the
    set is stored so decisions survive a refresh.
    """
    await require_paid_step(
        store, user.uid, payload.operation_id, "suggestions", payload.resume_text, payload.jd_text
    )
    batch_id = payload.operation_id
    try:
        response = await asyncio.to_thread(
            generate_suggestions,
            payload.resume_text,
            payload.jd_text,
            payload.qa_pairs,
            AIContext(uid=user.uid, workflow_id=batch_id),
            payload.requirements,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Suggestion generation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Suggestion generation is temporarily unavailable.",
        )

    response.batch_id = batch_id
    if db is not None and response.suggestions:
        def persist() -> list[Suggestion]:
            return suggestion_service.persist_batch(
                db, get_or_create_db_user(db, user), batch_id=batch_id,
                suggestions=response.suggestions, resume_id=payload.resume_id,
                prompt=response._prompt,
            )

        try:
            response.suggestions = await asyncio.to_thread(persist)
            response.persisted = True
        except Exception:
            # Storage is best-effort: the generated suggestions are still
            # returned, so the user never triggers a second generation.
            db.rollback()
            logger.exception("Could not persist suggestions for batch %s", batch_id)
    return response


class RewriteRequest(BaseModel):
    original: str = Field(..., min_length=3, max_length=8_000)
    section: str = Field(default="Experience", max_length=100)
    style: Literal["concise", "technical", "achievement", "ats", "impact"] = "concise"
    previous_attempt: str = Field(default="", max_length=8_000)
    resume_text: str = Field(..., min_length=1, max_length=config.MAX_TEXT_CHARS)
    jd_text: str = Field(default="", max_length=config.MAX_TEXT_CHARS)
    # The candidate's own answers; the only extra facts a rewrite may use.
    answers: List[str] = Field(default_factory=list, max_length=20)
    suggestion_id: Optional[UUID] = None
    operation_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class RewriteResponse(BaseModel):
    suggestion: str
    reason: str = ""
    jd_keywords: List[str] = Field(default_factory=list)
    needs_info: Optional[str] = None
    style: str
    validation: dict
    # The stored suggestion after the update, when ``suggestion_id`` was given.
    updated: Optional[Suggestion] = None


@router.post("/rewrite", response_model=RewriteResponse, dependencies=[_gpt_limit])
async def regenerate_suggestion(
    payload: RewriteRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
    db: Optional[Session] = Depends(get_optional_db),
):
    """Regenerate one sentence rewrite in the chosen style (part of a paid analysis)."""
    if not get_settings().get("features", {}).get("suggestion_regenerate", True):
        raise HTTPException(status_code=404, detail="Regeneration is currently unavailable.")
    row = None
    if payload.suggestion_id is not None and db is not None:
        def load():
            return suggestion_service.get_owned(
                db, get_or_create_db_user(db, user), payload.suggestion_id
            )

        try:
            row = await asyncio.to_thread(load)
        except suggestion_service.SuggestionNotFound as exc:
            raise HTTPException(status_code=404, detail="Suggestion not found.") from exc

    await require_paid_step(
        store, user.uid, payload.operation_id, "rewrite", payload.resume_text, payload.jd_text
    )
    answers = "\n".join(a for a in payload.answers if a)[:12_000]
    try:
        result = await asyncio.to_thread(
            rewrite_sentence,
            original=payload.original,
            section=payload.section,
            style=payload.style,
            supporting_context=answers,
            jd_text=payload.jd_text,
            previous_attempt=payload.previous_attempt,
            source_text=payload.resume_text + "\n" + stated_facts(answers),
            ctx=AIContext(uid=user.uid, workflow_id=payload.operation_id),
        )
    except HTTPException:
        raise
    except AITaskDisabled:
        raise HTTPException(status_code=404, detail="Regeneration is currently unavailable.")
    except Exception:
        logger.exception("Sentence rewrite failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not regenerate this suggestion. Your original is unchanged.",
        )

    updated = None
    if row is not None:
        try:
            updated = await asyncio.to_thread(
                suggestion_service.apply_regeneration, db, row, result
            )
        except Exception:
            db.rollback()
            logger.exception("Could not store regenerated suggestion")
    return RewriteResponse(
        suggestion=result["suggestion"], reason=result["reason"], jd_keywords=result["jd_keywords"],
        needs_info=result["needs_info"], style=result["style"], validation=result["validation"],
        updated=updated,
    )


@router.get("/styles")
def list_styles(_: AuthUser = Depends(get_current_user)) -> dict:
    return {"styles": list(REWRITE_STYLES)}


@router.get("/batches/{batch_id}", response_model=SuggestionsResponse)
def get_batch(
    batch_id: str,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    """Return the caller's stored suggestions for one generation."""
    items = suggestion_service.list_batch(db, user, batch_id[:64])
    return SuggestionsResponse(suggestions=items, batch_id=batch_id[:64], persisted=True)


class DecisionRequest(BaseModel):
    status: Literal["pending", "accepted", "rejected", "edited", "needs_clarification"]
    edited_text: Optional[str] = Field(default=None, max_length=8_000)


@router.patch("/{suggestion_id}", response_model=Suggestion)
def decide_suggestion(
    suggestion_id: UUID,
    payload: DecisionRequest,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    """Accept, reject, edit or revert one suggestion (owner only)."""
    try:
        return suggestion_service.decide(db, user, suggestion_id, payload.status, payload.edited_text)
    except suggestion_service.SuggestionNotFound as exc:
        raise HTTPException(status_code=404, detail="Suggestion not found.") from exc
    except suggestion_service.InvalidDecision as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class BulkDecisionRequest(BaseModel):
    ids: List[UUID] = Field(..., min_length=1, max_length=60)
    status: Literal["pending", "accepted", "rejected"]


@router.post("/batches/{batch_id}/decisions", response_model=SuggestionsResponse)
def decide_selected(
    batch_id: str,
    payload: BulkDecisionRequest,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    """Apply one decision to the selected suggestions of a batch."""
    try:
        items = suggestion_service.decide_many(db, user, batch_id[:64], payload.ids, payload.status)
    except suggestion_service.InvalidDecision as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return SuggestionsResponse(suggestions=items, batch_id=batch_id[:64], persisted=True)
