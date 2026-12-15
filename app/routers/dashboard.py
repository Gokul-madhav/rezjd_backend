"""Signed-in user's dashboard summary.

One request for the numbers the dashboard shows. Everything is read from the
caller's own rows; nothing is estimated or invented. Sections with no data
come back empty so the UI can show an honest empty state.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.ai_models import AIUsageLog, ResumeSuggestion
from app.db.job_models import Job, JobMatch, SavedJob
from app.db.models import CareerProfile, Resume, ResumeVersion, User
from app.deps import get_current_db_user, get_db
from app.services.career import build_completion, completion_counts

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


_TREND_POINTS = 12


def _rounded(value) -> Optional[int]:
    return round(float(value)) if value is not None else None


def _numbers(db: Session, user: User, since: datetime):
    """The career profile and every count and average on the dashboard.

    All in one query: the database answers each part in about a millisecond,
    while each separate round trip to it can take far longer.
    """
    def number(name: str, what, *where, join=None):
        query = select(what)
        if join is not None:
            query = query.join(*join)
        return query.where(*where).scalar_subquery().label(name)

    scored = (ResumeVersion.user_id == user.id, ResumeVersion.ats_score.is_not(None))
    matched = (JobMatch.user_id == user.id, Job.status == "active", Job.is_hidden.is_(False))
    job = (Job, Job.id == JobMatch.job_id)

    def used(name: str, task: str):
        return number(name, func.count(AIUsageLog.id), AIUsageLog.firebase_uid == user.firebase_uid,
                      AIUsageLog.created_at >= since, AIUsageLog.success.is_(True), AIUsageLog.task_type == task)

    def suggestions(name: str, *states: str):
        return number(name, func.count(ResumeSuggestion.id), ResumeSuggestion.user_id == user.id,
                      ResumeSuggestion.status.in_(states))

    row = db.execute(
        select(
            CareerProfile,
            *completion_counts(user.id),
            number("versions", func.count(ResumeVersion.id), *scored),
            number("average_ats", func.avg(ResumeVersion.ats_score), *scored),
            number("best_ats", func.max(ResumeVersion.ats_score), *scored),
            number("average_resume_match", func.avg(ResumeVersion.job_match_score), *scored),
            number("saved_jobs", func.count(SavedJob.id), SavedJob.user_id == user.id),
            number("matches_scored", func.count(JobMatch.id), *matched, join=job),
            number("average_job_match", func.avg(JobMatch.match_score), *matched, join=job),
            number("best_job_match", func.max(JobMatch.match_score), *matched, join=job),
            used("analyses", "resume_analysis"),
            used("suggestion_sets", "resume_suggestions"),
            used("resumes_generated", "latex_generation"),
            suggestions("suggestions_accepted", "accepted", "edited"),
            suggestions("suggestions_rejected", "rejected"),
            suggestions("suggestions_pending", "pending"),
        )
        .select_from(User).outerjoin(CareerProfile, CareerProfile.user_id == User.id)
        .where(User.id == user.id)
    ).one()
    return row.CareerProfile, row


@router.get("")
def get_dashboard(user: User = Depends(get_current_db_user), db: Session = Depends(get_db)) -> dict:
    now = datetime.now(timezone.utc)
    profile, numbers = _numbers(db, user, now - timedelta(days=30))

    version_columns = (
        ResumeVersion.resume_id, ResumeVersion.id, ResumeVersion.version_number, Resume.title,
        Resume.target_role, Resume.target_company, ResumeVersion.template_id, ResumeVersion.ats_score,
        ResumeVersion.job_match_score, ResumeVersion.created_at,
    )
    newest = (
        select(*version_columns).join(Resume, Resume.id == ResumeVersion.resume_id)
        .where(ResumeVersion.user_id == user.id).order_by(ResumeVersion.created_at.desc()).limit(_TREND_POINTS)
    )
    versions = db.execute(newest).all()
    recent_resumes = [{
        "resume_id": v.resume_id,
        "version_id": v.id,
        "version_number": v.version_number,
        "title": v.title,
        "target_role": v.target_role,
        "target_company": v.target_company,
        "template_id": v.template_id,
        "ats_score": v.ats_score,
        "job_match_score": v.job_match_score,
        "created_at": v.created_at,
    } for v in versions[:6]]

    # Oldest -> newest scores for the trend line (real generations only). The
    # same rows serve both lists, unless some of them have no score.
    scored = [v for v in versions if v.ats_score is not None]
    if len(scored) < len(versions) == _TREND_POINTS:
        scored = db.execute(newest.where(ResumeVersion.ats_score.is_not(None))).all()
    trend = [
        {"created_at": v.created_at, "ats_score": v.ats_score, "job_match_score": v.job_match_score}
        for v in reversed(scored)
    ]

    saved_preview = [dict(row._mapping) for row in db.execute(
        select(Job.id.label("job_id"), Job.title, Job.company_name, Job.location, Job.status, SavedJob.saved_at)
        .join(SavedJob, SavedJob.job_id == Job.id)
        .where(SavedJob.user_id == user.id).order_by(SavedJob.saved_at.desc()).limit(4)
    )]

    activity = [{
        "type": "resume_generated", "at": item["created_at"],
        "title": item["title"], "detail": f"Version {item['version_number']}",
    } for item in recent_resumes[:4]] + [{
        "type": "job_saved", "at": item["saved_at"],
        "title": item["title"], "detail": item["company_name"],
    } for item in saved_preview]

    def _at(entry: dict) -> datetime:
        value = entry["at"]
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)

    activity.sort(key=_at, reverse=True)

    return {
        "display_name": user.display_name,
        "profile_completion": build_completion(profile, numbers),
        "resumes": {
            "total": int(numbers.resumes or 0),
            "versions": int(numbers.versions or 0),
            "recent": recent_resumes,
        },
        "scores": {
            "average_ats": _rounded(numbers.average_ats),
            "best_ats": _rounded(numbers.best_ats),
            "average_match": _rounded(numbers.average_resume_match),
            "trend": trend,
        },
        "jobs": {
            "saved": int(numbers.saved_jobs or 0),
            "saved_preview": saved_preview,
            "matches_scored": int(numbers.matches_scored or 0),
            "average_match": _rounded(numbers.average_job_match),
            "best_match": _rounded(numbers.best_job_match),
        },
        "usage_30d": {
            "analyses": int(numbers.analyses or 0),
            "suggestion_sets": int(numbers.suggestion_sets or 0),
            "resumes_generated": int(numbers.resumes_generated or 0),
        },
        "suggestions": {
            "accepted": int(numbers.suggestions_accepted or 0),
            "rejected": int(numbers.suggestions_rejected or 0),
            "pending": int(numbers.suggestions_pending or 0),
        },
        "recent_activity": activity[:6],
    }
