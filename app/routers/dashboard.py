"""Signed-in user's dashboard summary.

One request for the numbers the dashboard shows. Everything is read from the
caller's own rows; nothing is estimated or invented. Sections with no data
come back empty so the UI can show an honest empty state.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.ai_models import AIUsageLog, ResumeSuggestion
from app.db.job_models import Job, JobMatch, SavedJob
from app.db.models import Resume, ResumeVersion, User
from app.deps import get_current_db_user, get_db
from app.services.career import get_profile, profile_completion

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("")
def get_dashboard(user: User = Depends(get_current_db_user), db: Session = Depends(get_db)) -> dict:
    now = datetime.now(timezone.utc)
    d30 = now - timedelta(days=30)

    completion = profile_completion(db, user, get_profile(db, user.id))

    latest_versions = db.execute(
        select(ResumeVersion, Resume.title, Resume.target_role, Resume.target_company)
        .join(Resume, Resume.id == ResumeVersion.resume_id)
        .where(ResumeVersion.user_id == user.id)
        .order_by(ResumeVersion.created_at.desc())
        .limit(6)
    ).all()
    recent_resumes = [{
        "resume_id": version.resume_id,
        "version_id": version.id,
        "version_number": version.version_number,
        "title": title,
        "target_role": role,
        "target_company": company,
        "template_id": version.template_id,
        "ats_score": version.ats_score,
        "job_match_score": version.job_match_score,
        "created_at": version.created_at,
    } for version, title, role, company in latest_versions]

    score_row = db.execute(
        select(func.avg(ResumeVersion.ats_score), func.max(ResumeVersion.ats_score),
               func.avg(ResumeVersion.job_match_score), func.count())
        .where(ResumeVersion.user_id == user.id, ResumeVersion.ats_score.is_not(None))
    ).one()
    # Oldest -> newest scores for the trend line (real generations only).
    trend = [
        {"created_at": created, "ats_score": ats, "job_match_score": match}
        for created, ats, match in db.execute(
            select(ResumeVersion.created_at, ResumeVersion.ats_score, ResumeVersion.job_match_score)
            .where(ResumeVersion.user_id == user.id, ResumeVersion.ats_score.is_not(None))
            .order_by(ResumeVersion.created_at.desc()).limit(12)
        )
    ][::-1]

    saved_jobs = db.scalar(select(func.count()).select_from(SavedJob).where(SavedJob.user_id == user.id)) or 0
    saved_preview = [{
        "job_id": job.id, "title": job.title, "company_name": job.company_name,
        "location": job.location, "status": job.status, "saved_at": saved_at,
    } for job, saved_at in db.execute(
        select(Job, SavedJob.saved_at).join(SavedJob, SavedJob.job_id == Job.id)
        .where(SavedJob.user_id == user.id).order_by(SavedJob.saved_at.desc()).limit(4)
    )]
    match_row = db.execute(
        select(func.count(), func.avg(JobMatch.match_score), func.max(JobMatch.match_score))
        .join(Job, Job.id == JobMatch.job_id)
        .where(JobMatch.user_id == user.id, Job.status == "active", Job.is_hidden.is_(False))
    ).one()

    usage = dict(db.execute(
        select(AIUsageLog.task_type, func.count())
        .where(AIUsageLog.firebase_uid == user.firebase_uid, AIUsageLog.created_at >= d30,
               AIUsageLog.success.is_(True))
        .group_by(AIUsageLog.task_type)
    ).all())
    suggestion_states = dict(db.execute(
        select(ResumeSuggestion.status, func.count())
        .where(ResumeSuggestion.user_id == user.id).group_by(ResumeSuggestion.status)
    ).all())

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
        "profile_completion": completion,
        "resumes": {
            "total": db.scalar(select(func.count()).select_from(Resume).where(Resume.user_id == user.id)) or 0,
            "versions": int(score_row[3] or 0),
            "recent": recent_resumes,
        },
        "scores": {
            "average_ats": round(float(score_row[0])) if score_row[0] is not None else None,
            "best_ats": int(score_row[1]) if score_row[1] is not None else None,
            "average_match": round(float(score_row[2])) if score_row[2] is not None else None,
            "trend": trend,
        },
        "jobs": {
            "saved": int(saved_jobs),
            "saved_preview": saved_preview,
            "matches_scored": int(match_row[0] or 0),
            "average_match": round(float(match_row[1])) if match_row[1] is not None else None,
            "best_match": int(match_row[2]) if match_row[2] is not None else None,
        },
        "usage_30d": {
            "analyses": int(usage.get("resume_analysis", 0)),
            "suggestion_sets": int(usage.get("resume_suggestions", 0)),
            "resumes_generated": int(usage.get("latex_generation", 0)),
        },
        "suggestions": {
            "accepted": int(suggestion_states.get("accepted", 0)) + int(suggestion_states.get("edited", 0)),
            "rejected": int(suggestion_states.get("rejected", 0)),
            "pending": int(suggestion_states.get("pending", 0)),
        },
        "recent_activity": activity[:6],
    }
