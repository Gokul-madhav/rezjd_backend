"""Phase 2 Job Intelligence API (authenticated users).

All endpoints derive identity from the verified Firebase token; saved jobs,
preferences, matches and notifications are always filtered by that user.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, defer

from app import config
from app.db.job_models import EMPLOYMENT_TYPES, WORKPLACE_TYPES, Job, JobMatch, JobPreference, Notification, SavedJob
from app.db.models import User
from app.deps import get_current_db_user, get_db
from app.rate_limit import user_rate_limit
from app.services import storage
from app.schemas.jobs import (
    JobDetail,
    JobListItem,
    JobListResponse,
    JobMatchOut,
    JobPreferenceIn,
    JobPreferenceOut,
    MatchProfileRequest,
    MatchSummary,
    NotificationListResponse,
    NotificationOut,
    Pagination,
    RecommendationResponse,
    SavedJobListResponse,
    SavedJobNotesUpdate,
    SavedJobOut,
    SaveJobRequest,
)
from app.services.career import profile_completion, get_profile
from app.services.jobs.matching_service import label_for
from app.services.jobs.recommendation_service import match_jobs, recommend
from app.services.jobs.normalization import text_to_html
from app.services.jobs.search_service import SORT_OPTIONS, JobFilters, search_jobs

router = APIRouter(tags=["jobs"])
_rate = Depends(user_rate_limit("jobs", config.RATE_LIMIT_JOBS_PER_MINUTE))

SENIORITY_LEVELS = ("intern", "junior", "mid", "senior", "lead", "principal", "director", "executive")
_SNIPPET_CHARS = 280


def _snippet(job: Job) -> Optional[str]:
    text = (job.description_text or "").strip()
    if not text:
        return None
    text = " ".join(text.split())
    return text[:_SNIPPET_CHARS].rsplit(" ", 1)[0] + "…" if len(text) > _SNIPPET_CHARS else text


def _match_summary(match: Optional[JobMatch], reason: Optional[str] = None) -> Optional[MatchSummary]:
    if match is None:
        return None
    label, text = label_for(match.match_score)
    return MatchSummary(
        score=match.match_score, label=label, label_text=text,
        confidence=(match.explanation or {}).get("confidence"), reason=reason,
        matched_skills=list(match.matched_skills or [])[:10],
        missing_skills=list(match.missing_skills or [])[:10],
    )


def _list_item(job: Job, *, saved: set, matches: dict, reasons: Optional[dict] = None) -> JobListItem:
    item = JobListItem.model_validate(job)
    item.snippet = _snippet(job)
    item.source_provider = job.source.provider if job.source else None
    item.is_saved = job.id in saved
    item.match = _match_summary(matches.get(job.id), (reasons or {}).get(job.id))
    return item


def _saved_ids(db: Session, user: User, job_ids: list[UUID]) -> set:
    if not job_ids:
        return set()
    return set(db.scalars(
        select(SavedJob.job_id).where(SavedJob.user_id == user.id, SavedJob.job_id.in_(job_ids))
    ))


def _csv(values: Optional[list[str]], allowed: tuple[str, ...], name: str) -> list[str]:
    out: list[str] = []
    for raw in values or []:
        for part in raw.split(","):
            part = part.strip().lower()
            if not part:
                continue
            if part not in allowed:
                raise HTTPException(status_code=422, detail=f"Invalid {name}: {part}.")
            out.append(part)
    return list(dict.fromkeys(out))


def _get_job_or_404(db: Session, job_id: UUID) -> Job:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


# ---------------------------------------------------------------------------
# Search & discovery
# ---------------------------------------------------------------------------
@router.get("/jobs", response_model=JobListResponse, dependencies=[_rate])
def list_jobs(
    q: Optional[str] = Query(default=None, max_length=200),
    title: Optional[str] = Query(default=None, max_length=200),
    company: Optional[str] = Query(default=None, max_length=200),
    location: Optional[str] = Query(default=None, max_length=200),
    country: Optional[str] = Query(default=None, max_length=120),
    workplace: Optional[list[str]] = Query(default=None),
    employment: Optional[list[str]] = Query(default=None),
    seniority: Optional[list[str]] = Query(default=None),
    salary_min: Optional[float] = Query(default=None, ge=0, le=1e11),
    salary_max: Optional[float] = Query(default=None, ge=0, le=1e11),
    skills: Optional[list[str]] = Query(default=None),
    posted_within_days: Optional[int] = Query(default=None, ge=1, le=365),
    min_match: Optional[int] = Query(default=None, ge=0, le=100),
    saved: Optional[bool] = Query(default=None),
    sort: str = Query(default="relevance"),
    limit: int = Query(default=20, ge=1, le=50),
    offset: int = Query(default=0, ge=0, le=10_000),
    with_match: bool = Query(default=True),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    if sort not in SORT_OPTIONS:
        raise HTTPException(status_code=422, detail=f"sort must be one of: {', '.join(SORT_OPTIONS)}.")
    if salary_min is not None and salary_max is not None and salary_max < salary_min:
        raise HTTPException(status_code=422, detail="salary_max must be >= salary_min.")
    skill_list = [s.strip() for raw in (skills or []) for s in raw.split(",") if s.strip()][:10]
    if any(len(s) > 100 for s in skill_list):
        raise HTTPException(status_code=422, detail="Skill filters must be at most 100 characters.")
    posted_after = None
    if posted_within_days:
        posted_after = datetime.now(timezone.utc) - timedelta(days=posted_within_days)

    filters = JobFilters(
        q=(q or "").strip() or None, title=(title or "").strip() or None,
        company=(company or "").strip() or None, location=(location or "").strip() or None,
        country=(country or "").strip() or None,
        workplace_types=_csv(workplace, WORKPLACE_TYPES, "workplace"),
        employment_types=_csv(employment, EMPLOYMENT_TYPES, "employment"),
        seniority=_csv(seniority, SENIORITY_LEVELS, "seniority"),
        salary_min=salary_min, salary_max=salary_max, skills=skill_list,
        posted_after=posted_after, min_match=min_match, saved=saved,
    )
    if (sort == "match" or min_match is not None):
        # Make sure the newest candidates have fresh scores before filtering/sorting by them.
        recent = db.scalars(
            select(Job).options(defer(Job.description)).where(Job.status == "active")
            .order_by(func.coalesce(Job.posted_at, Job.first_seen_at).desc())
            .limit(config.JOB_RECOMMEND_CANDIDATES)
        )
        match_jobs(db, user, list(recent))

    jobs, total = search_jobs(db, filters, user_id=user.id, sort=sort, limit=limit, offset=offset)
    matches = match_jobs(db, user, jobs) if with_match else {}
    saved_set = _saved_ids(db, user, [j.id for j in jobs])
    return JobListResponse(
        items=[_list_item(j, saved=saved_set, matches=matches) for j in jobs],
        pagination=Pagination(total=total, limit=limit, offset=offset, has_more=offset + len(jobs) < total),
    )


@router.get("/jobs/recommended", response_model=RecommendationResponse, dependencies=[_rate])
def recommended_jobs(
    limit: int = Query(default=20, ge=1, le=50),
    offset: int = Query(default=0, ge=0, le=1000),
    min_score: int = Query(default=0, ge=0, le=100),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    ranked, total, profile = recommend(db, user, limit=limit, offset=offset, min_score=min_score)
    jobs = [r[0] for r in ranked]
    saved_set = _saved_ids(db, user, [j.id for j in jobs])
    matches = {r[0].id: r[1] for r in ranked}
    reasons = {r[0].id: r[3] for r in ranked}
    completion = profile_completion(db, user, get_profile(db, user.id))
    tips: list[str] = []
    if not profile.skills:
        tips.append("Add skills in your Career Workspace to improve skill matching.")
    if not profile.target_roles and not profile.current_title:
        tips.append("Set target roles in Job Preferences to improve role matching.")
    if profile.years_of_experience is None:
        tips.append("Add your years of experience to your profile.")
    if not (profile.preferred_locations or profile.preferred_workplace_types or profile.preferred_countries):
        tips.append("Set location or remote/hybrid preferences in Job Preferences.")
    return RecommendationResponse(
        items=[_list_item(j, saved=saved_set, matches=matches, reasons=reasons) for j in jobs],
        pagination=Pagination(total=total, limit=limit, offset=offset, has_more=offset + len(jobs) < total),
        profile_completeness={"percentage": completion["percentage"], "tips": tips,
                              "profile_is_empty": profile.is_empty},
    )


@router.post("/jobs/match-profile", response_model=list[MatchSummary], dependencies=[_rate])
def match_profile(
    payload: MatchProfileRequest,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    """Bounded batch scoring (max 50 jobs) for explicitly requested listings."""
    ids = list(dict.fromkeys(payload.job_ids))
    jobs = list(db.scalars(select(Job).options(defer(Job.description)).where(Job.id.in_(ids))))
    matches = match_jobs(db, user, jobs)
    order = {jid: i for i, jid in enumerate(ids)}
    return [
        _match_summary(matches[j.id]) for j in sorted(jobs, key=lambda j: order[j.id]) if j.id in matches
    ]


@router.get("/jobs/{job_id}", response_model=JobDetail, dependencies=[_rate])
def job_detail(
    job_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    job = _get_job_or_404(db, job_id)
    saved = db.scalar(select(SavedJob).where(SavedJob.user_id == user.id, SavedJob.job_id == job.id))
    matches = match_jobs(db, user, [job])
    detail = JobDetail.model_validate(job)
    # Full HTML: object storage first, then the Postgres copy, and finally a
    # version rebuilt from the plain text so a lost HTML copy never shows a
    # job as having no description.
    html = storage.get_job_description_html(job.description_html_r2_key) if job.description_html_r2_key else None
    detail.description = html or job.description or text_to_html(job.description_text)
    detail.snippet = _snippet(job)
    detail.source_provider = job.source.provider if job.source else None
    detail.is_saved = saved is not None
    detail.saved_notes = saved.notes if saved else None
    detail.match = _match_summary(matches.get(job.id))
    return detail


@router.get("/jobs/{job_id}/match", response_model=JobMatchOut, dependencies=[_rate])
def job_match(
    job_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    job = _get_job_or_404(db, job_id)
    match = match_jobs(db, user, [job])[job.id]
    exp = match.explanation or {}
    label, text = label_for(match.match_score)
    return JobMatchOut(
        job_id=job.id, score=match.match_score, label=label, label_text=text,
        confidence=exp.get("confidence", "low"),
        matched_skills=list(match.matched_skills or []),
        missing_skills=list(match.missing_skills or []),
        matched_preferred_skills=exp.get("matched_preferred_skills", []),
        dimensions=exp.get("dimensions", []), highlights=exp.get("highlights", []),
        limitations=exp.get("limitations", []), disclaimer=exp.get("disclaimer", ""),
        algorithm_version=match.algorithm_version, computed_at=match.computed_at,
    )


# ---------------------------------------------------------------------------
# Saved jobs
# ---------------------------------------------------------------------------
@router.get("/saved-jobs", response_model=SavedJobListResponse, dependencies=[_rate])
def list_saved_jobs(
    q: Optional[str] = Query(default=None, max_length=200),
    include_inactive: bool = Query(default=True),
    limit: int = Query(default=20, ge=1, le=50),
    offset: int = Query(default=0, ge=0, le=10_000),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    stmt = select(SavedJob).join(Job, Job.id == SavedJob.job_id).where(SavedJob.user_id == user.id)
    if not include_inactive:
        stmt = stmt.where(Job.status == "active")
    if q and q.strip():
        pattern = "%" + q.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        stmt = stmt.where(Job.title.ilike(pattern, escape="\\") | Job.company_name.ilike(pattern, escape="\\"))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = list(db.scalars(stmt.order_by(SavedJob.saved_at.desc(), SavedJob.id).limit(limit).offset(offset)))
    jobs = [r.job for r in rows]
    matches = {
        m.job_id: m for m in db.scalars(
            select(JobMatch).where(JobMatch.user_id == user.id, JobMatch.job_id.in_([j.id for j in jobs]))
        )
    } if jobs else {}
    saved_set = {j.id for j in jobs}
    return SavedJobListResponse(
        items=[
            SavedJobOut(id=r.id, saved_at=r.saved_at, notes=r.notes,
                        job=_list_item(r.job, saved=saved_set, matches=matches))
            for r in rows
        ],
        pagination=Pagination(total=total, limit=limit, offset=offset, has_more=offset + len(rows) < total),
    )


@router.post("/saved-jobs", response_model=SavedJobOut, status_code=status.HTTP_201_CREATED,
             dependencies=[_rate])
def save_job(
    payload: SaveJobRequest,
    response: Response,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    job = _get_job_or_404(db, payload.job_id)
    row = db.scalar(select(SavedJob).where(SavedJob.user_id == user.id, SavedJob.job_id == job.id))
    if row is None:
        row = SavedJob(user_id=user.id, job_id=job.id, notes=payload.notes)
        db.add(row)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            row = db.scalar(select(SavedJob).where(SavedJob.user_id == user.id, SavedJob.job_id == job.id))
            response.status_code = status.HTTP_200_OK
    else:
        if payload.notes is not None:
            row.notes = payload.notes
            db.commit()
        response.status_code = status.HTTP_200_OK
    db.refresh(row)
    return SavedJobOut(id=row.id, saved_at=row.saved_at, notes=row.notes,
                       job=_list_item(job, saved={job.id}, matches={}))


@router.patch("/saved-jobs/{job_id}", response_model=SavedJobOut, dependencies=[_rate])
def update_saved_job(
    job_id: UUID,
    payload: SavedJobNotesUpdate,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    row = db.scalar(select(SavedJob).where(SavedJob.user_id == user.id, SavedJob.job_id == job_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Saved job not found.")
    row.notes = (payload.notes or "").strip() or None
    db.commit()
    db.refresh(row)
    return SavedJobOut(id=row.id, saved_at=row.saved_at, notes=row.notes,
                       job=_list_item(row.job, saved={row.job_id}, matches={}))


@router.delete("/saved-jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[_rate])
def unsave_job(
    job_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    row = db.scalar(select(SavedJob).where(SavedJob.user_id == user.id, SavedJob.job_id == job_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Saved job not found.")
    db.delete(row)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Preferences
# ---------------------------------------------------------------------------
@router.get("/job-preferences/me", response_model=JobPreferenceOut)
def read_preferences(user: User = Depends(get_current_db_user), db: Session = Depends(get_db)):
    prefs = db.scalar(select(JobPreference).where(JobPreference.user_id == user.id))
    return JobPreferenceOut.model_validate(prefs) if prefs else JobPreferenceOut()


@router.put("/job-preferences/me", response_model=JobPreferenceOut)
def upsert_preferences(
    payload: JobPreferenceIn,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    prefs = db.scalar(select(JobPreference).where(JobPreference.user_id == user.id))
    if prefs is None:
        prefs = JobPreference(
            user_id=user.id, target_roles=[], preferred_locations=[], preferred_countries=[],
            preferred_workplace_types=[], preferred_employment_types=[], excluded_companies=[],
            required_skills=[],
        )
        db.add(prefs)
    for field, value in payload.model_dump(exclude_unset=True).items():
        if field in {"target_roles", "preferred_locations", "preferred_countries",
                     "preferred_workplace_types", "preferred_employment_types",
                     "excluded_companies", "required_skills"}:
            value = value or []
        if field == "alerts_enabled" and value is None:
            value = False
        setattr(prefs, field, value)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Preferences were updated concurrently; retry.")
    db.refresh(prefs)
    return JobPreferenceOut.model_validate(prefs)


# ---------------------------------------------------------------------------
# In-app notifications (job alerts foundation)
# ---------------------------------------------------------------------------
@router.get("/notifications", response_model=NotificationListResponse)
def list_notifications(
    unread_only: bool = Query(default=False),
    limit: int = Query(default=20, ge=1, le=50),
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    stmt = select(Notification).where(Notification.user_id == user.id)
    if unread_only:
        stmt = stmt.where(Notification.read_at.is_(None))
    items = list(db.scalars(stmt.order_by(Notification.created_at.desc()).limit(limit)))
    unread = db.scalar(
        select(func.count()).select_from(Notification)
        .where(Notification.user_id == user.id, Notification.read_at.is_(None))
    ) or 0
    return NotificationListResponse(items=[NotificationOut.model_validate(n) for n in items],
                                    unread_count=unread)


@router.post("/notifications/{notification_id}/read", response_model=NotificationOut)
def mark_notification_read(
    notification_id: UUID,
    user: User = Depends(get_current_db_user),
    db: Session = Depends(get_db),
):
    note = db.scalar(select(Notification).where(
        Notification.id == notification_id, Notification.user_id == user.id
    ))
    if note is None:
        raise HTTPException(status_code=404, detail="Notification not found.")
    if note.read_at is None:
        note.read_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(note)
    return NotificationOut.model_validate(note)


@router.post("/notifications/read-all", status_code=status.HTTP_204_NO_CONTENT)
def mark_all_read(user: User = Depends(get_current_db_user), db: Session = Depends(get_db)):
    now = datetime.now(timezone.utc)
    for note in db.scalars(select(Notification).where(
        Notification.user_id == user.id, Notification.read_at.is_(None)
    )):
        note.read_at = now
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
