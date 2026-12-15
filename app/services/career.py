"""Career Workspace domain services.

Routers stay thin; ownership, normalization, completion and version-number
concurrency rules live here so every endpoint applies them consistently.
"""
from __future__ import annotations

import logging
import os
import re
import unicodedata
from datetime import datetime, timezone
from typing import Optional, TypeVar
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    CareerProfile,
    Education,
    Experience,
    Project,
    Resume,
    ResumeVersion,
    Skill,
    User,
    UserSkill,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

_COUNTED = {
    "education": Education, "experience": Experience, "skills": UserSkill,
    "projects": Project, "resumes": Resume,
}


class ResumeNotFoundError(RuntimeError):
    """Raised when a requested resume is not owned by the authenticated user."""


class DuplicateSkillError(RuntimeError):
    """Raised when the user already has the normalized skill."""


class VersionConflictError(RuntimeError):
    """Raised after repeated optimistic version-number races."""


def normalize_skill_name(name: str) -> str:
    """Normalize a skill for duplicate detection.

    Case, width variants, surrounding whitespace and repeated internal spaces
    are folded.  The display name is preserved separately.
    """
    value = unicodedata.normalize("NFKC", name or "").strip().casefold()
    value = re.sub(r"\s+", " ", value)
    return value


def get_owned(db: Session, model: type[T], object_id: UUID, user_id: UUID) -> Optional[T]:
    """Fetch a row only when it belongs to ``user_id``.

    Returning ``None`` for a cross-user ID lets routers emit 404 rather than
    leaking the existence of another user's record.
    """
    return db.scalar(select(model).where(model.id == object_id, model.user_id == user_id))


def get_profile(db: Session, user_id: UUID) -> Optional[CareerProfile]:
    return db.scalar(select(CareerProfile).where(CareerProfile.user_id == user_id))


def get_or_create_profile(db: Session, user_id: UUID) -> CareerProfile:
    profile = get_profile(db, user_id)
    if profile is None:
        profile = CareerProfile(user_id=user_id, target_roles=[], preferred_locations=[])
        db.add(profile)
        try:
            db.flush()
        except IntegrityError:
            # Concurrent first PUT: use the row the other request created.
            db.rollback()
            profile = get_profile(db, user_id)
            if profile is None:
                raise
    return profile


def completion_counts(user_id: UUID) -> list:
    """Count columns to add to a query, so they need no round trip of their own."""
    return [
        select(func.count()).select_from(model).where(model.user_id == user_id).scalar_subquery().label(name)
        for name, model in _COUNTED.items()
    ]


def profile_completion(db: Session, user: User, profile: Optional[CareerProfile]) -> dict:
    return build_completion(profile, db.execute(select(*completion_counts(user.id))).one())


def build_completion(profile: Optional[CareerProfile], row) -> dict:
    """Completion from a row that holds the ``completion_counts`` columns."""
    counts = {name: int(getattr(row, name) or 0) for name in _COUNTED}

    checks: list[tuple[str, bool]] = [
        ("full_name", bool(profile and profile.full_name)),
        ("professional_title", bool(profile and profile.professional_title)),
        ("email", bool(profile and profile.email)),
        ("phone", bool(profile and profile.phone)),
        ("location", bool(profile and profile.location)),
        ("professional_summary", bool(profile and profile.professional_summary)),
        ("target_roles", bool(profile and profile.target_roles)),
        ("years_of_experience", bool(profile and profile.years_of_experience is not None)),
        ("education", counts["education"] > 0),
        ("experience", counts["experience"] > 0),
        ("skills", counts["skills"] > 0),
        ("projects", counts["projects"] > 0),
    ]
    completed = [name for name, done in checks if done]
    missing = [name for name, done in checks if not done]
    total = len(checks)
    percentage = round(len(completed) / total * 100) if total else 0
    return {
        "percentage": percentage,
        "total_fields": total,
        "completed_fields": completed,
        "missing_fields": missing,
        "has_profile": profile is not None,
        "counts": counts,
    }


def get_or_create_skill(
    db: Session, name: str, category: Optional[str] = None
) -> Skill:
    normalized = normalize_skill_name(name)
    if not normalized:
        raise ValueError("Skill name is empty after normalization.")
    if len(normalized) > 100:
        raise ValueError("Skill name must be at most 100 characters.")

    skill = db.scalar(select(Skill).where(Skill.normalized_name == normalized))
    if skill is not None:
        if category and not skill.category:
            skill.category = category.strip()[:100]
        return skill

    candidate = Skill(
        name=name.strip()[:100],
        normalized_name=normalized,
        category=(category.strip()[:100] if category else None),
    )
    try:
        with db.begin_nested():
            db.add(candidate)
            db.flush()
        return candidate
    except IntegrityError:
        try:
            db.expunge(candidate)
        except Exception:
            pass
        skill = db.scalar(select(Skill).where(Skill.normalized_name == normalized))
        if skill is None:
            raise
        return skill


def add_user_skill(
    db: Session,
    user_id: UUID,
    name: str,
    category: Optional[str],
    proficiency_level: Optional[str],
    years_of_experience: Optional[float],
) -> UserSkill:
    skill = get_or_create_skill(db, name, category)
    existing = db.scalar(
        select(UserSkill).where(
            UserSkill.user_id == user_id, UserSkill.skill_id == skill.id
        )
    )
    if existing is not None:
        raise DuplicateSkillError("This skill is already in your profile.")

    link = UserSkill(
        user_id=user_id,
        skill_id=skill.id,
        proficiency_level=proficiency_level,
        years_of_experience=years_of_experience,
    )
    db.add(link)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise DuplicateSkillError("This skill is already in your profile.") from exc
    return link


def sanitize_metadata_text(value: Optional[str], *, limit: int) -> Optional[str]:
    """Trim control characters from short metadata fields."""
    if value is None:
        return None
    cleaned = "".join(ch for ch in value if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    cleaned = cleaned.strip()
    return cleaned[:limit] or None


def sanitize_filename(value: Optional[str]) -> Optional[str]:
    """Keep only a basename, never a path or control characters.

    This is metadata only; uploaded files are still processed in memory and
    never written to persistent storage.
    """
    if not value:
        return None
    name = str(value).replace("\\", "/").split("/")[-1]
    name = os.path.basename(name)
    name = "".join(ch for ch in name if ord(ch) >= 32)
    name = re.sub(r"\s+", " ", name).strip()
    return name[:255] or None


def _next_version_number(db: Session, resume_id: UUID) -> int:
    current = db.scalar(
        select(func.max(ResumeVersion.version_number)).where(
            ResumeVersion.resume_id == resume_id
        )
    )
    return int(current or 0) + 1


def persist_generated_resume(
    db: Session,
    user: User,
    *,
    resume_id: Optional[UUID],
    title: Optional[str],
    target_role: Optional[str],
    target_company: Optional[str],
    source_resume_filename: Optional[str],
    job_description: Optional[str],
    template_id: str,
    latex_source: str,
    ats_score: int,
    job_match_score: int,
    target_pages: Optional[int],
) -> dict:
    """Create/append a resume version after a successful generation.

    Version numbering is computed inside the transaction and the unique
    ``(resume_id, version_number)`` constraint resolves races: a losing writer
    retries with the next number instead of overwriting history.
    """
    resume: Optional[Resume] = None
    if resume_id is not None:
        resume = get_owned(db, Resume, resume_id, user.id)
        if resume is None:
            raise ResumeNotFoundError("Resume not found.")
    else:
        clean_title = sanitize_metadata_text(title, limit=200)
        if not clean_title:
            role = sanitize_metadata_text(target_role, limit=200)
            clean_title = f"{role} Resume" if role else "Generated Resume"
        resume = Resume(
            user_id=user.id,
            title=clean_title,
            target_role=sanitize_metadata_text(target_role, limit=200),
            target_company=sanitize_metadata_text(target_company, limit=200),
            source_resume_filename=sanitize_filename(source_resume_filename),
            job_description=job_description or None,
            status="active",
        )
        db.add(resume)
        db.flush()

    snapshot = {
        "template_id": template_id,
        "target_pages": target_pages,
        "ats_score": ats_score,
        "job_match_score": job_match_score,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    version: Optional[ResumeVersion] = None
    last_error: Optional[Exception] = None
    for _ in range(5):
        candidate = ResumeVersion(
            resume_id=resume.id,
            user_id=user.id,
            version_number=_next_version_number(db, resume.id),
            template_id=template_id,
            latex_source=latex_source or None,
            pdf_storage_key=None,
            content_snapshot=snapshot,
            ats_score=ats_score,
            job_match_score=job_match_score,
            generation_status="succeeded",
            generation_error=None,
        )
        try:
            with db.begin_nested():
                db.add(candidate)
                db.flush()
            version = candidate
            break
        except IntegrityError as exc:
            last_error = exc
            try:
                db.expunge(candidate)
            except Exception:
                pass

    if version is None:
        raise VersionConflictError("Could not allocate a resume version.") from last_error

    resume.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(version)
    return {
        "resume_id": resume.id,
        "resume_version_id": version.id,
        "version_number": version.version_number,
    }


def resume_summary(db: Session, resume: Resume) -> dict:
    count = db.scalar(
        select(func.count())
        .select_from(ResumeVersion)
        .where(ResumeVersion.resume_id == resume.id)
    ) or 0
    latest = db.scalar(
        select(ResumeVersion)
        .where(ResumeVersion.resume_id == resume.id)
        .order_by(ResumeVersion.version_number.desc())
        .limit(1)
    )
    return {
        "id": resume.id,
        "user_id": resume.user_id,
        "title": resume.title,
        "target_role": resume.target_role,
        "target_company": resume.target_company,
        "source_resume_filename": resume.source_resume_filename,
        "status": resume.status,
        "created_at": resume.created_at,
        "updated_at": resume.updated_at,
        "version_count": int(count),
        "latest_template_id": latest.template_id if latest else None,
        "latest_ats_score": latest.ats_score if latest else None,
        "latest_job_match_score": latest.job_match_score if latest else None,
    }
