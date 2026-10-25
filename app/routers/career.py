"""Career Workspace API: profile, education, experience, skills and projects.

Every query filters by the ``user_id`` resolved from the verified Firebase
token.  IDs in URLs are never trusted as proof of ownership.
"""
from __future__ import annotations

import logging
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app import config
from app.auth import AuthUser, get_current_user
from app.rate_limit import user_rate_limit
from app.services.career_import import merge_career_data
from app.services.resume_parser import parse_resume
from app.db.models import Education, Experience, Project, Skill, User, UserSkill
from app.deps import get_current_db_user, get_db
from app.schemas.career import (
    CareerProfileOut,
    CareerProfileUpdate,
    EducationCreate,
    EducationOut,
    EducationUpdate,
    ExperienceCreate,
    ExperienceOut,
    ExperienceUpdate,
    ProfileCompletionOut,
    ProjectCreate,
    ProjectOut,
    ProjectUpdate,
    SkillOut,
    UserSkillCreate,
    UserSkillOut,
    UserSkillUpdate,
    validate_date_range,
)
from app.services.career import (
    DuplicateSkillError,
    add_user_skill,
    get_or_create_profile,
    get_owned,
    get_profile,
    profile_completion,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["career-workspace"])


class ResumeImportRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, max_length=config.MAX_TEXT_CHARS)
    # Hyperlinks embedded in the uploaded file (returned by /upload/resume).
    links: list[str] = Field(default_factory=list, max_length=50)


class ResumeImportOut(BaseModel):
    profile_updated: bool
    added: dict[str, int]
    skipped: dict[str, int]


def _not_found(detail: str = "Record not found.") -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)


def _apply_patch(db: Session, obj, data: dict) -> None:
    for field, value in data.items():
        setattr(obj, field, value)
    db.add(obj)


# ---------------------------------------------------------------------------
# Career profile
# ---------------------------------------------------------------------------
@router.get(
    "/profile/me",
    response_model=CareerProfileOut,
    summary="Get the authenticated user's career profile",
)
def read_profile(
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    profile = get_profile(db, user.id)
    if profile is None:
        raise _not_found("Career profile not found.")
    return profile


@router.put(
    "/profile/me",
    response_model=CareerProfileOut,
    summary="Create or update the authenticated user's career profile",
)
def upsert_profile(
    payload: CareerProfileUpdate,
    auth_user: AuthUser = Depends(get_current_user),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    profile = get_or_create_profile(db, user.id)
    data = payload.model_dump(exclude_unset=True)

    # A verified Firebase email is a safe default on first creation only; it is
    # never used as an identity key and the user can change it.
    if "email" not in data and not profile.email and auth_user.email:
        profile.email = auth_user.email

    for field, value in data.items():
        if field in {"target_roles", "preferred_locations", "certifications",
                     "awards", "languages", "interests"}:
            setattr(profile, field, value or [])
        else:
            setattr(profile, field, value)
    db.add(profile)
    db.commit()
    db.refresh(profile)
    return profile


@router.get(
    "/profile/me/completion",
    response_model=ProfileCompletionOut,
    summary="Profile completeness (not an employability score)",
)
def read_profile_completion(
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    return profile_completion(db, user, get_profile(db, user.id))


@router.post(
    "/profile/me/import-resume",
    response_model=ResumeImportOut,
    dependencies=[Depends(user_rate_limit("career_import", config.RATE_LIMIT_GPT_PER_MINUTE))],
    summary="Parse resume text and merge it into the workspace",
)
def import_resume(
    payload: ResumeImportRequest,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    """Rule-based parse (no AI call), then a non-destructive merge."""
    text = payload.resume_text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="resume_text is empty.")
    links = [l.strip()[:500] for l in payload.links if isinstance(l, str) and l.strip()]
    try:
        extracted = parse_resume(text, links)
    except Exception:
        logger.exception("Resume parsing failed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Could not read career details from this resume.",
        )
    try:
        return merge_career_data(db, user, extracted)
    except Exception:
        db.rollback()
        raise


# ---------------------------------------------------------------------------
# Education
# ---------------------------------------------------------------------------
@router.get("/education", response_model=list[EducationOut])
def list_education(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    return list(
        db.scalars(
            select(Education)
            .where(Education.user_id == user.id)
            .order_by(Education.display_order.asc(), Education.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    )


@router.post(
    "/education",
    response_model=EducationOut,
    status_code=status.HTTP_201_CREATED,
)
def create_education(
    payload: EducationCreate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = Education(user_id=user.id, **payload.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.get("/education/{education_id}", response_model=EducationOut)
def read_education(
    education_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Education, education_id, user.id)
    if record is None:
        raise _not_found("Education record not found.")
    return record


@router.patch("/education/{education_id}", response_model=EducationOut)
def update_education(
    education_id: UUID,
    payload: EducationUpdate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Education, education_id, user.id)
    if record is None:
        raise _not_found("Education record not found.")

    data = payload.model_dump(exclude_unset=True)
    try:
        validate_date_range(
            data.get("start_date", record.start_date),
            data.get("end_date", record.end_date),
            data.get("is_current", record.is_current),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _apply_patch(db, record, data)
    db.commit()
    db.refresh(record)
    return record


@router.delete("/education/{education_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_education(
    education_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Education, education_id, user.id)
    if record is None:
        raise _not_found("Education record not found.")
    db.delete(record)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Experience
# ---------------------------------------------------------------------------
@router.get("/experience", response_model=list[ExperienceOut])
def list_experience(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    return list(
        db.scalars(
            select(Experience)
            .where(Experience.user_id == user.id)
            .order_by(Experience.display_order.asc(), Experience.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    )


@router.post(
    "/experience",
    response_model=ExperienceOut,
    status_code=status.HTTP_201_CREATED,
)
def create_experience(
    payload: ExperienceCreate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = Experience(user_id=user.id, **payload.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.get("/experience/{experience_id}", response_model=ExperienceOut)
def read_experience(
    experience_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Experience, experience_id, user.id)
    if record is None:
        raise _not_found("Experience record not found.")
    return record


@router.patch("/experience/{experience_id}", response_model=ExperienceOut)
def update_experience(
    experience_id: UUID,
    payload: ExperienceUpdate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Experience, experience_id, user.id)
    if record is None:
        raise _not_found("Experience record not found.")

    data = payload.model_dump(exclude_unset=True)
    try:
        validate_date_range(
            data.get("start_date", record.start_date),
            data.get("end_date", record.end_date),
            data.get("is_current", record.is_current),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _apply_patch(db, record, data)
    db.commit()
    db.refresh(record)
    return record


@router.delete("/experience/{experience_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_experience(
    experience_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Experience, experience_id, user.id)
    if record is None:
        raise _not_found("Experience record not found.")
    db.delete(record)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------
@router.get("/projects", response_model=list[ProjectOut])
def list_projects(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    return list(
        db.scalars(
            select(Project)
            .where(Project.user_id == user.id)
            .order_by(Project.display_order.asc(), Project.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    )


@router.post(
    "/projects",
    response_model=ProjectOut,
    status_code=status.HTTP_201_CREATED,
)
def create_project(
    payload: ProjectCreate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = Project(user_id=user.id, **payload.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.get("/projects/{project_id}", response_model=ProjectOut)
def read_project(
    project_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Project, project_id, user.id)
    if record is None:
        raise _not_found("Project not found.")
    return record


@router.patch("/projects/{project_id}", response_model=ProjectOut)
def update_project(
    project_id: UUID,
    payload: ProjectUpdate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Project, project_id, user.id)
    if record is None:
        raise _not_found("Project not found.")

    data = payload.model_dump(exclude_unset=True)
    try:
        validate_date_range(
            data.get("start_date", record.start_date),
            data.get("end_date", record.end_date),
            data.get("is_current", record.is_current),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _apply_patch(db, record, data)
    db.commit()
    db.refresh(record)
    return record


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    record = get_owned(db, Project, project_id, user.id)
    if record is None:
        raise _not_found("Project not found.")
    db.delete(record)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
@router.get("/skills", response_model=list[SkillOut])
def list_skill_catalog(
    q: Optional[str] = Query(default=None, max_length=100),
    limit: int = Query(default=50, ge=1, le=200),
    _: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Search the shared normalized skill catalog."""
    stmt = select(Skill)
    if q and q.strip():
        normalized = q.strip().casefold()
        stmt = stmt.where(Skill.normalized_name.contains(normalized))
    stmt = stmt.order_by(Skill.name.asc()).limit(limit)
    return list(db.scalars(stmt))


@router.get("/profile/me/skills", response_model=list[UserSkillOut])
def list_user_skills(
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    return list(
        db.scalars(
            select(UserSkill)
            .options(joinedload(UserSkill.skill))
            .where(UserSkill.user_id == user.id)
            .order_by(Skill.name.asc())
            .join(Skill, Skill.id == UserSkill.skill_id)
            .limit(limit)
            .offset(offset)
        ).unique()
    )


@router.post(
    "/profile/me/skills",
    response_model=UserSkillOut,
    status_code=status.HTTP_201_CREATED,
)
def create_user_skill(
    payload: UserSkillCreate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    try:
        link = add_user_skill(
            db,
            user.id,
            payload.name,
            payload.category,
            payload.proficiency_level,
            payload.years_of_experience,
        )
        db.commit()
    except DuplicateSkillError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    link = db.scalar(
        select(UserSkill)
        .options(joinedload(UserSkill.skill))
        .where(UserSkill.id == link.id)
    )
    return link


@router.patch("/profile/me/skills/{user_skill_id}", response_model=UserSkillOut)
def update_user_skill(
    user_skill_id: UUID,
    payload: UserSkillUpdate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    link = get_owned(db, UserSkill, user_skill_id, user.id)
    if link is None:
        raise _not_found("Skill not found.")
    data = payload.model_dump(exclude_unset=True)
    _apply_patch(db, link, data)
    db.commit()
    link = db.scalar(
        select(UserSkill)
        .options(joinedload(UserSkill.skill))
        .where(UserSkill.id == user_skill_id)
    )
    return link


@router.delete(
    "/profile/me/skills/{user_skill_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_user_skill(
    user_skill_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    link = get_owned(db, UserSkill, user_skill_id, user.id)
    if link is None:
        raise _not_found("Skill not found.")
    db.delete(link)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
