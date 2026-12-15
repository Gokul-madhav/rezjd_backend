"""Resume library and version-history endpoints.

These read the metadata written by the existing resume-generation flow.  PDF
bytes are not stored in PostgreSQL; the existing on-demand compile/download
path remains authoritative for PDF delivery.
"""
from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Resume, ResumeVersion, User
from app.deps import get_current_db_user, get_db
from app import config
from app.schemas.career import (
    LatestResumeTextOut,
    ResumeDetailOut,
    ResumeOut,
    ResumeVersionOut,
    ResumeVersionSummaryOut,
)
from app.services.career import get_owned, resume_summary
from app.services.latex_text import latex_to_text

router = APIRouter(prefix="/resumes", tags=["resume-library"])


def _not_found(detail: str = "Resume not found.") -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)


@router.get("", response_model=list[ResumeOut])
def list_resumes(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    resumes = list(
        db.scalars(
            select(Resume)
            .where(Resume.user_id == user.id)
            .order_by(Resume.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    return [ResumeOut(**resume_summary(db, resume)) for resume in resumes]


@router.get("/latest/text", response_model=LatestResumeTextOut)
def read_latest_resume_text(
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    """The newest generated resume as text, so it can be tailored to another job."""
    row = db.execute(
        select(ResumeVersion, Resume)
        .join(Resume, Resume.id == ResumeVersion.resume_id)
        .where(
            ResumeVersion.user_id == user.id,
            Resume.user_id == user.id,
            ResumeVersion.generation_status == "succeeded",
            ResumeVersion.latex_source.is_not(None),
        )
        .order_by(ResumeVersion.created_at.desc(), ResumeVersion.version_number.desc())
        .limit(1)
    ).first()
    text = latex_to_text(row[0].latex_source) if row else ""
    if not text:
        raise _not_found("No generated resume yet.")
    version, resume = row
    return LatestResumeTextOut(
        resume_id=resume.id,
        title=resume.title,
        target_role=resume.target_role,
        target_company=resume.target_company,
        version_number=version.version_number,
        created_at=version.created_at,
        text=text[: config.MAX_TEXT_CHARS],
    )


@router.get("/{resume_id}", response_model=ResumeDetailOut)
def read_resume(
    resume_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    resume = get_owned(db, Resume, resume_id, user.id)
    if resume is None:
        raise _not_found()
    data = resume_summary(db, resume)
    data["job_description"] = resume.job_description
    return ResumeDetailOut(**data)


@router.get("/{resume_id}/versions", response_model=list[ResumeVersionSummaryOut])
def list_resume_versions(
    resume_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    resume = get_owned(db, Resume, resume_id, user.id)
    if resume is None:
        raise _not_found()
    return list(
        db.scalars(
            select(ResumeVersion)
            .where(
                ResumeVersion.resume_id == resume.id,
                ResumeVersion.user_id == user.id,
            )
            .order_by(ResumeVersion.version_number.desc())
            .limit(limit)
            .offset(offset)
        )
    )


@router.get(
    "/{resume_id}/versions/{version_id}",
    response_model=ResumeVersionOut,
)
def read_resume_version(
    resume_id: UUID,
    version_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    resume = get_owned(db, Resume, resume_id, user.id)
    if resume is None:
        raise _not_found()
    version = db.scalar(
        select(ResumeVersion).where(
            ResumeVersion.id == version_id,
            ResumeVersion.resume_id == resume.id,
            ResumeVersion.user_id == user.id,
        )
    )
    if version is None:
        raise _not_found("Resume version not found.")
    return version
