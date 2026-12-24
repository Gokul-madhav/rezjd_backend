"""Persistence and approval workflow for resume suggestions.

Every suggestion has its own decision state. Nothing is accepted by default,
the original text is always kept, and only the owner can read or change a
suggestion (every query filters on ``user_id``).
"""
from __future__ import annotations

import uuid
from typing import Any, Iterable, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.ai_models import SUGGESTION_STATUSES, ResumeSuggestion
from app.db.models import Resume, User
from app.models import Suggestion, SuggestionValidation


class SuggestionNotFound(LookupError):
    pass


class InvalidDecision(ValueError):
    pass


def to_schema(row: ResumeSuggestion) -> Suggestion:
    validation = row.validation if isinstance(row.validation, dict) else {}
    return Suggestion(
        id=str(row.id),
        section=row.section,
        original=row.original_text,
        suggestion=row.suggested_text,
        reason=row.explanation or "",
        impact=row.impact if row.impact in ("high", "medium", "low") else "medium",
        type=row.suggestion_type,
        category=row.category,
        style=(validation.get("style") if isinstance(validation.get("style"), str) else None),
        jd_keywords=[str(k) for k in (row.related_keywords or [])][:20],
        evidence=row.evidence,
        needs_info=row.clarification_question,
        target=(validation.get("target") if isinstance(validation.get("target"), str) else None),
        validation=SuggestionValidation(
            status=str(validation.get("status") or "verified"),
            flags=list(validation.get("flags") or [])[:20],
            messages=[str(m) for m in (validation.get("messages") or [])][:20],
        ),
        status=row.status,
        edited_text=row.user_edited_text,
    )


def persist_batch(
    db: Session, user: User, *, batch_id: str, suggestions: list[Suggestion],
    resume_id: Optional[uuid.UUID] = None,
    prompt: tuple[Optional[uuid.UUID], Optional[str]] = (None, None),
) -> list[Suggestion]:
    """Store a freshly generated set. Returns suggestions carrying their row ids."""
    if resume_id is not None:
        # Silently drop a resume the caller does not own.
        resume_id = db.scalar(
            select(Resume.id).where(Resume.id == resume_id, Resume.user_id == user.id)
        )
    rows: list[ResumeSuggestion] = []
    for item in suggestions:
        validation = item.validation.model_dump()
        if item.style:
            validation["style"] = item.style
        if item.target:
            validation["target"] = item.target
        row = ResumeSuggestion(
            user_id=user.id, resume_id=resume_id, batch_id=batch_id, section=item.section,
            suggestion_type=item.type, category=item.category, original_text=item.original,
            suggested_text=item.suggestion, explanation=item.reason, impact=item.impact,
            related_keywords=item.jd_keywords, evidence=item.evidence,
            clarification_question=item.needs_info, validation=validation, status=item.status,
            prompt_version_id=prompt[0], prompt_version_label=prompt[1],
        )
        db.add(row)
        rows.append(row)
    db.commit()
    return [to_schema(row) for row in rows]


def list_batch(db: Session, user: User, batch_id: str) -> list[Suggestion]:
    rows = db.scalars(
        select(ResumeSuggestion)
        .where(ResumeSuggestion.user_id == user.id, ResumeSuggestion.batch_id == batch_id)
        .order_by(ResumeSuggestion.created_at, ResumeSuggestion.id)
    )
    return [to_schema(row) for row in rows]


def get_owned(db: Session, user: User, suggestion_id: uuid.UUID) -> ResumeSuggestion:
    row = db.scalar(
        select(ResumeSuggestion).where(
            ResumeSuggestion.id == suggestion_id, ResumeSuggestion.user_id == user.id
        )
    )
    if row is None:
        raise SuggestionNotFound("Suggestion not found.")
    return row


def _apply_decision(row: ResumeSuggestion, status: str, edited_text: Optional[str]) -> None:
    if status not in SUGGESTION_STATUSES:
        raise InvalidDecision("Unknown status.")
    if status == "edited":
        text = (edited_text or "").strip()
        if not text:
            raise InvalidDecision("Edited text is required.")
        row.user_edited_text = text[:8000]
    elif status == "pending":
        # "Revert to original": forget the edit, keep the suggestion itself.
        row.user_edited_text = None
    row.status = status


def decide(db: Session, user: User, suggestion_id: uuid.UUID, status: str,
           edited_text: Optional[str] = None) -> Suggestion:
    row = get_owned(db, user, suggestion_id)
    _apply_decision(row, status, edited_text)
    db.commit()
    db.refresh(row)
    return to_schema(row)


def decide_many(db: Session, user: User, batch_id: str, ids: Iterable[uuid.UUID],
                status: str) -> list[Suggestion]:
    if status not in ("accepted", "rejected", "pending"):
        raise InvalidDecision("Bulk decisions support accepted, rejected or pending.")
    rows = list(db.scalars(
        select(ResumeSuggestion).where(
            ResumeSuggestion.user_id == user.id,
            ResumeSuggestion.batch_id == batch_id,
            ResumeSuggestion.id.in_(set(ids)),
        )
    ))
    for row in rows:
        _apply_decision(row, status, None)
    db.commit()
    return [to_schema(row) for row in rows]


def apply_regeneration(db: Session, row: ResumeSuggestion, result: dict[str, Any]) -> Suggestion:
    """Replace a suggestion's text with a regenerated one; its decision resets."""
    validation = dict(result["validation"])
    validation["style"] = result.get("style")
    if isinstance(row.validation, dict) and row.validation.get("target"):
        validation["target"] = row.validation["target"]
    row.suggested_text = result["suggestion"]
    row.explanation = result.get("reason") or row.explanation
    row.related_keywords = result.get("jd_keywords") or []
    row.clarification_question = result.get("needs_info")
    row.validation = validation
    row.user_edited_text = None
    row.status = "needs_clarification" if result.get("needs_info") else "pending"
    prompt = result.get("prompt") or (None, None)
    row.prompt_version_id, row.prompt_version_label = prompt[0], prompt[1]
    db.commit()
    db.refresh(row)
    return to_schema(row)


def link_to_version(db: Session, user: User, batch_id: str, resume_id: Optional[uuid.UUID],
                    version_id: Optional[uuid.UUID]) -> None:
    """Attach a batch to the resume version it produced (best effort)."""
    if not batch_id or resume_id is None:
        return
    rows = db.scalars(
        select(ResumeSuggestion).where(
            ResumeSuggestion.user_id == user.id, ResumeSuggestion.batch_id == batch_id
        )
    )
    for row in rows:
        row.resume_id = resume_id
        if row.status in ("accepted", "edited"):
            row.resume_version_id = version_id
    db.commit()
