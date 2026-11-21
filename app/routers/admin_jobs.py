"""Admin-only job source management and ingestion monitoring.

Protected by the existing ``require_admin`` dependency (server-side allowlist
or trusted custom claim). Ordinary users get 403.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import case, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, defer

from app import config
from app.auth import AuthUser, require_admin
from app.db.job_models import SCHEDULER_SETTING_ID, Job, JobIngestionRun, SchedulerSetting, JobSource
from app.db.session import session_scope
from app.services.jobs import run_control
from app.deps import get_db
from app.rate_limit import user_rate_limit
from app.schemas.jobs import (
    JobCleanupOut,
    JobCleanupRun,
    JobCleanupUpdate,
    AdminJobListResponse,
    AdminJobOut,
    CareerSitePreviewJob,
    CareerSitePreviewOut,
    CareerSitePreviewRequest,
    IngestionRunOut,
    JobSourceCreate,
    JobSourceOut,
    JobSourceUpdate,
    JobVisibilityUpdate,
    SchedulerSettingsOut,
    SchedulerSettingsUpdate,
)
from app.services import scheduler as scheduler_service
from app.services.jobs.base_connector import ConnectorConfigError, ConnectorFetchError
from app.services.jobs.career_site_connector import collect_career_site, detect_ats
from app.services.jobs.failure_classifier import HUMAN_LABELS, classify_exception
from app.services.jobs.safe_fetch import FetchBlocked, PoliteCrawler, UnsafeURL, validate_public_url
from app.services.jobs.ingestion_service import (
    IngestionInProgress,
    advance_schedule,
    count_jobs_older_than,
    create_source,
    delete_job,
    delete_source,
    reset_source_health,
    run_ingestion,
    set_jobs_hidden_for_source,
    source_is_runnable,
    stale_days_for,
    start_run,
    utcnow,
)
from app.services.jobs.source_registry import PROVIDER_INFO, get_connector, supported_providers

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin-jobs"])


def _source_out(db: Session, source: JobSource, counts: Optional[dict] = None) -> JobSourceOut:
    out = JobSourceOut.model_validate(source)
    c = (counts or {}).get(source.id)
    if c is None:
        row = db.execute(
            select(
                func.count(),
                func.sum(case((Job.status == "active", 1), else_=0)),
                func.sum(case((Job.is_hidden.is_(True), 1), else_=0)),
            ).where(Job.source_id == source.id)
        ).one()
        c = (row[0] or 0, row[1] or 0, row[2] or 0)
    out.total_jobs, out.active_jobs, out.hidden_jobs = int(c[0]), int(c[1]), int(c[2])
    out.stale_days = stale_days_for(source)
    out.needs_manual_intervention = source.source_status == "blocked"
    # Internal bookkeeping (HTTP validators) is not configuration to display.
    out.configuration = {k: v for k, v in (out.configuration or {}).items() if not k.startswith("_")}
    return out


def _run_out(run: JobIngestionRun, source_name: Optional[str] = None) -> IngestionRunOut:
    out = IngestionRunOut.model_validate(run)
    out.source_name = source_name
    out.control = run_control.control_state(run)
    if out.failure_class in run_control.CONTROL_FLAGS:
        out.failure_class = None  # a pending pause/stop request, not a failure
    if run.completed_at and run.started_at:
        out.duration_seconds = round((run.completed_at - run.started_at).total_seconds(), 1)
    return out


@router.get("/job-sources/providers")
def list_providers(_: AuthUser = Depends(require_admin)) -> dict:
    return {"providers": supported_providers(), "info": PROVIDER_INFO}


class DetectRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=1000)


@router.post("/job-sources/detect")
def detect_source(
    payload: DetectRequest,
    _: AuthUser = Depends(require_admin),
    __: None = Depends(user_rate_limit("career_preview", 10)),
) -> dict:
    """Identify the ATS behind a career URL from evidence, without saving anything.

    Evidence is the URL itself or an ATS reference found in the page HTML.
    When nothing is found the source is reported as unknown - it is never
    guessed from how a page looks.
    """
    try:
        url = validate_public_url(payload.url)
    except UnsafeURL as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    found = detect_ats(url)
    evidence = "url"
    note = None
    if found is None:
        try:
            crawler = PoliteCrawler()
            page = crawler.get(url)
            found = detect_ats(page.url, page.text)
            evidence = "page_html"
        except (FetchBlocked, UnsafeURL) as exc:
            return {
                "detected": False, "provider": None, "identifier": None, "evidence": None,
                "failure_class": classify_exception(exc).value, "note": str(exc)[:500],
            }
    if found is None:
        return {
            "detected": False, "provider": None, "identifier": None, "evidence": None,
            "failure_class": None,
            "note": "No supported ATS was identified. Add it as a career site, or configure a connector manually.",
        }
    provider, identifier = found
    id_field = {"greenhouse": "board_token", "lever": "site", "ashby": "board",
                "smartrecruiters": "company_id"}.get(provider)
    return {
        "detected": True, "provider": provider, "identifier": identifier, "evidence": evidence,
        "suggested_configuration": {id_field: identifier} if id_field else {},
        "failure_class": None, "note": note,
    }


@router.get("/job-sources/health")
def sources_health(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    """Ingestion monitoring across every source."""
    now = utcnow()
    sources = list(db.scalars(select(JobSource)))
    enabled = [s for s in sources if s.is_enabled]
    cooling = [s for s in enabled if s.source_status == "temporarily_unavailable"]
    blocked = [s for s in enabled if s.source_status == "blocked"]
    since = now - timedelta(days=7)
    runs = db.execute(
        select(
            func.count(),
            func.sum(case((JobIngestionRun.status == "failed", 1), else_=0)),
            func.sum(JobIngestionRun.records_fetched), func.sum(JobIngestionRun.records_created),
            func.sum(JobIngestionRun.records_updated), func.sum(JobIngestionRun.records_skipped),
            func.sum(JobIngestionRun.error_count),
        ).where(JobIngestionRun.started_at >= since)
    ).one()
    durations = [
        (completed - started).total_seconds()
        for started, completed in db.execute(
            select(JobIngestionRun.started_at, JobIngestionRun.completed_at)
            .where(JobIngestionRun.started_at >= since, JobIngestionRun.completed_at.is_not(None))
            .limit(2000)
        )
    ]
    by_class = dict(db.execute(
        select(JobIngestionRun.failure_class, func.count())
        .where(JobIngestionRun.started_at >= since, JobIngestionRun.failure_class.is_not(None))
        .group_by(JobIngestionRun.failure_class)
    ).all())
    return {
        "total_sources": len(sources),
        "enabled_sources": len(enabled),
        "healthy_sources": len([s for s in enabled if s.source_status == "active"]),
        "cooling_down_sources": len(cooling),
        "blocked_sources": len(blocked),
        "needs_manual_intervention": [
            {"id": s.id, "name": s.name, "provider": s.provider,
             "failure_class": s.last_failure_class, "last_failure_at": s.last_failure_at,
             "summary": (s.last_error_summary or "")[:300]}
            for s in blocked
        ],
        "last_successful_run_at": max((s.last_successful_at for s in sources if s.last_successful_at), default=None),
        "last_attempted_run_at": max((s.last_attempted_at for s in sources if s.last_attempted_at), default=None),
        "last_7_days": {
            "runs": int(runs[0] or 0), "failed_runs": int(runs[1] or 0),
            "jobs_fetched": int(runs[2] or 0), "jobs_created": int(runs[3] or 0),
            "jobs_updated": int(runs[4] or 0), "duplicates_skipped": int(runs[5] or 0),
            "errors": int(runs[6] or 0),
            "average_duration_seconds": round(sum(durations) / len(durations), 1) if durations else None,
            "outcomes": by_class,
        },
        "failure_labels": {fc.value: label for fc, label in HUMAN_LABELS.items()},
        "checked_at": now,
    }


@router.post("/job-sources/{source_id}/reset-health", response_model=JobSourceOut)
def reset_health(
    source_id: UUID, admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
):
    """Manual intervention: clear a cooldown / blocked state so the source may be tried again."""
    source = db.get(JobSource, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Job source not found.")
    logger.info("Admin %s reset health for source %s", admin.uid, source_id)
    return _source_out(db, reset_source_health(db, source))


@router.get("/job-sources", response_model=list[JobSourceOut])
def list_sources(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)):
    sources = list(db.scalars(select(JobSource).order_by(JobSource.name)))
    counts = {
        sid: (total, active, hidden) for sid, total, active, hidden in db.execute(
            select(
                Job.source_id, func.count(),
                func.sum(case((Job.status == "active", 1), else_=0)),
                func.sum(case((Job.is_hidden.is_(True), 1), else_=0)),
            ).group_by(Job.source_id)
        )
    }
    return [_source_out(db, s, {s.id: counts.get(s.id, (0, 0, 0))}) for s in sources]


@router.post("/job-sources", response_model=JobSourceOut, status_code=status.HTTP_201_CREATED)
def add_source(
    payload: JobSourceCreate, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
):
    try:
        source = create_source(
            db, name=payload.name, provider=payload.provider,
            configuration=payload.configuration, is_enabled=payload.is_enabled,
            crawl_interval_minutes=payload.crawl_interval_minutes,
        )
    except ConnectorConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="A source with this provider and name exists.") from exc
    # Seed its own next_run_at immediately, rather than leaving it null - a
    # null next_run_at reads as "due now" to the scheduler, so every newly
    # added scenario would fire on the very next tick together with whatever
    # else happens to be due at that moment, instead of waiting out its own
    # schedule like the admin configured.
    settings = scheduler_service.get_or_create_settings(db)
    advance_schedule(db, source, settings.interval_minutes)
    return _source_out(db, source)


@router.patch("/job-sources/{source_id}", response_model=JobSourceOut)
def update_source(
    source_id: UUID, payload: JobSourceUpdate,
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
):
    source = db.get(JobSource, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Job source not found.")
    data = payload.model_dump(exclude_unset=True)
    if "configuration" in data:
        try:
            connector = get_connector(source.provider)
            cfg = connector.validate_config(data["configuration"] or {})
        except ConnectorConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        source.configuration = cfg
        source.base_url = connector.endpoint(cfg)
    if data.get("name"):
        source.name = data["name"].strip()[:200]
    if data.get("is_enabled") is not None:
        source.is_enabled = data["is_enabled"]
    interval_changed = (
        "crawl_interval_minutes" in data
        and data["crawl_interval_minutes"] != source.crawl_interval_minutes
    )
    if "crawl_interval_minutes" in data:
        source.crawl_interval_minutes = data["crawl_interval_minutes"]
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="A source with this provider and name exists.") from exc
    db.refresh(source)
    if interval_changed:
        # Re-seed from now with the new interval instead of waiting for the
        # old next_run_at to lapse first - a schedule change should take
        # effect for this scenario right away, not after its stale timer.
        settings = scheduler_service.get_or_create_settings(db)
        advance_schedule(db, source, settings.interval_minutes)
    return _source_out(db, source)


@router.delete("/job-sources/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_source(source_id: UUID, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)):
    """Delete a source and every job it owns (R2 description objects cleaned up first)."""
    source = db.get(JobSource, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Job source not found.")
    delete_source(db, source)


def _background_ingest(source_id: UUID, run_id: UUID) -> None:
    try:
        with session_scope() as db:
            source = db.get(JobSource, source_id)
            run = db.get(JobIngestionRun, run_id)
            if source is not None and run is not None:
                run_ingestion(db, source, trigger="admin", run=run)
                # A manual "scrape now" still advances the per-source schedule,
                # so the next automatic tick doesn't immediately re-run it.
                settings = scheduler_service.get_or_create_settings(db)
                advance_schedule(db, source, settings.interval_minutes)
    except Exception:
        logger.exception("Background ingestion failed for source %s", source_id)


@router.post("/job-sources/{source_id}/ingest", response_model=IngestionRunOut,
             status_code=status.HTTP_202_ACCEPTED)
def trigger_ingestion(
    source_id: UUID, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
):
    """Start a bounded ingestion run in a background thread (one per source)."""
    if not config.JOB_INGESTION_ENABLED:
        raise HTTPException(
            status_code=409,
            detail="API-triggered ingestion is disabled (JOB_INGESTION_ENABLED=false). Use the CLI.",
        )
    source = db.get(JobSource, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Job source not found.")
    if not source.is_enabled:
        raise HTTPException(status_code=409, detail="Enable the source before ingesting.")
    runnable, reason = source_is_runnable(source)
    if not runnable:
        # A site that refused or rate-limited us is not re-requested on demand.
        raise HTTPException(status_code=409, detail=reason + " Reset its health to retry sooner.")
    try:
        run = start_run(db, source, "admin")
    except IngestionInProgress as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    threading.Thread(target=_background_ingest, args=(source.id, run.id), daemon=True).start()
    return _run_out(run, source.name)


def _control_run(run_id: UUID, action: str, db: Session) -> IngestionRunOut:
    try:
        run = run_control.request_control(db, run_id, action)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Ingestion run not found.") from exc
    except run_control.RunNotRunning as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    source = db.get(JobSource, run.source_id)
    return _run_out(run, source.name if source else None)


@router.post("/job-ingestion-runs/{run_id}/pause", response_model=IngestionRunOut)
def pause_run(run_id: UUID, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)):
    """Pause a running scrape at its next safe point (before the next request)."""
    return _control_run(run_id, "pause", db)


@router.post("/job-ingestion-runs/{run_id}/resume", response_model=IngestionRunOut)
def resume_run(run_id: UUID, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)):
    """Resume a paused scrape where it left off."""
    return _control_run(run_id, "resume", db)


@router.post("/job-ingestion-runs/{run_id}/stop", response_model=IngestionRunOut)
def stop_run(run_id: UUID, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)):
    """Stop a running (or paused) scrape. Jobs already saved are kept."""
    return _control_run(run_id, "stop", db)


@router.post("/career-sites/preview", response_model=CareerSitePreviewOut)
def preview_career_site(
    payload: CareerSitePreviewRequest,
    _: AuthUser = Depends(require_admin),
    __: None = Depends(user_rate_limit("career_preview", 10)),
):
    """Dry run: detect the ATS / structured data and show sample jobs. Saves nothing."""
    connector = get_connector("career_site")
    try:
        cfg = connector.validate_config({
            "career_url": payload.career_url, "company_name": payload.company_name,
            "max_pages": payload.max_pages,
        })
        result = collect_career_site(cfg)
    except ConnectorConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ConnectorFetchError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    sample = [
        CareerSitePreviewJob(
            title=j.title, location=j.location, workplace_type=j.workplace_type,
            employment_type=j.employment_type, application_url=j.application_url, posted_at=j.posted_at,
        )
        for j in result["jobs"][:10]
    ]
    return CareerSitePreviewOut(
        career_url=cfg["career_url"], strategy=result["strategy"],
        detected_ats=result.get("detected_ats"), detected_board=result.get("detected_board"),
        total_found=len(result["jobs"]), pages_fetched=result["pages"], notes=result["notes"], sample=sample,
    )


@router.get("/job-ingestion-runs", response_model=list[IngestionRunOut])
def list_runs(
    source_id: Optional[UUID] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    failed_only: bool = Query(default=False),
    _: AuthUser = Depends(require_admin),
    db: Session = Depends(get_db),
):
    stmt = select(JobIngestionRun, JobSource.name).join(JobSource, JobSource.id == JobIngestionRun.source_id)
    if source_id:
        stmt = stmt.where(JobIngestionRun.source_id == source_id)
    if failed_only:
        stmt = stmt.where(JobIngestionRun.status.in_(("failed", "partial")))
    return [
        _run_out(run, name)
        for run, name in db.execute(stmt.order_by(JobIngestionRun.started_at.desc()).limit(limit))
    ]


@router.get("/job-health")
def job_health(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    """Freshness overview across all sources."""
    by_status = dict(db.execute(select(Job.status, func.count()).group_by(Job.status)).all())
    newest = db.scalar(select(func.max(Job.first_seen_at)))
    last_seen = db.scalar(select(func.max(Job.last_seen_at)))
    failing = db.scalar(
        select(func.count()).select_from(JobSource)
        .where(JobSource.is_enabled.is_(True), JobSource.last_error_summary.is_not(None))
    ) or 0
    return {
        "jobs_by_status": by_status,
        "newest_job_first_seen_at": newest,
        "latest_job_seen_at": last_seen,
        "sources_with_errors": failing,
        "api_ingestion_enabled": config.JOB_INGESTION_ENABLED,
        "checked_at": datetime.now(timezone.utc),
    }


@router.get("/scheduler", response_model=SchedulerSettingsOut)
def get_scheduler(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)):
    out = SchedulerSettingsOut.model_validate(scheduler_service.get_or_create_settings(db))
    out.this_server = scheduler_service.INSTANCE_ID
    out.r2_bucket = config.R2_BUCKET or None
    return out


@router.patch("/scheduler", response_model=SchedulerSettingsOut)
def update_scheduler(
    payload: SchedulerSettingsUpdate, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
):
    settings = scheduler_service.get_or_create_settings(db)
    data = payload.model_dump(exclude_unset=True)
    if "enabled" in data:
        settings.enabled = data["enabled"]
    if "interval_minutes" in data:
        settings.interval_minutes = data["interval_minutes"]
    db.commit()
    db.refresh(settings)
    return settings


def _background_run_all() -> None:
    try:
        with session_scope() as db:
            settings = db.get(SchedulerSetting, SCHEDULER_SETTING_ID)
            summary = scheduler_service.run_all_enabled_sources(db, trigger="admin")
            if settings is not None:
                now = utcnow()
                settings.last_run_at = now
                settings.last_run_status = "failed" if summary["sources_failed"] else "succeeded"
                settings.last_run_summary = (
                    f"{summary['sources_run']} source(s) run, {summary['sources_failed']} failed, "
                    f"{summary['created']} created, {summary['updated']} updated."
                )[:2000]
                db.commit()
    except Exception:
        logger.exception("Manual 'run all sources now' failed")


# ---------------------------------------------------------------------------
# Old-job cleanup: manual "delete now" plus the automatic on/off + age.
# ---------------------------------------------------------------------------

def _cleanup_out(db: Session, settings: SchedulerSetting, days: Optional[int] = None) -> JobCleanupOut:
    days = days or settings.cleanup_max_age_days
    return JobCleanupOut(
        enabled=settings.cleanup_enabled,
        max_age_days=settings.cleanup_max_age_days,
        sweep_minutes=config.JOB_MAX_AGE_SWEEP_MINUTES,
        last_run_at=settings.cleanup_last_run_at,
        last_summary=settings.cleanup_last_summary,
        running=scheduler_service._cleanup_lock.locked(),
        eligible_count=count_jobs_older_than(db, days),
        total_jobs=db.scalar(select(func.count()).select_from(Job)) or 0,
    )


@router.get("/job-cleanup", response_model=JobCleanupOut)
def get_job_cleanup(
    days: Optional[int] = Query(default=None, ge=1, le=3650),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
):
    """Cleanup settings, plus how many jobs ``days`` (default: the saved age) would delete."""
    return _cleanup_out(db, scheduler_service.get_or_create_settings(db), days)


@router.patch("/job-cleanup", response_model=JobCleanupOut)
def update_job_cleanup(
    payload: JobCleanupUpdate, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
):
    settings = scheduler_service.get_or_create_settings(db)
    data = payload.model_dump(exclude_unset=True)
    if data.get("enabled") is not None:
        settings.cleanup_enabled = data["enabled"]
    if data.get("max_age_days") is not None:
        settings.cleanup_max_age_days = data["max_age_days"]
    db.commit()
    db.refresh(settings)
    return _cleanup_out(db, settings)


def _background_cleanup(days: int) -> None:
    try:
        with session_scope() as db:
            scheduler_service.run_job_cleanup(db, days=days, trigger="Manual")
    except Exception:
        logger.exception("Manual job cleanup failed")


@router.post("/job-cleanup/run", status_code=status.HTTP_202_ACCEPTED)
def run_job_cleanup_now(payload: JobCleanupRun, _: AuthUser = Depends(require_admin)) -> dict:
    """Delete jobs older than ``max_age_days`` now (saved jobs kept), in the background."""
    if scheduler_service._cleanup_lock.locked():
        raise HTTPException(status_code=409, detail="A cleanup is already running.")
    threading.Thread(target=_background_cleanup, args=(payload.max_age_days,), daemon=True).start()
    return {"status": "started"}


@router.post("/scheduler/run-now", status_code=status.HTTP_202_ACCEPTED)
def run_scheduler_now(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    """Ingest every enabled source immediately, in a background thread."""
    if not config.JOB_INGESTION_ENABLED:
        raise HTTPException(
            status_code=409,
            detail="API-triggered ingestion is disabled (JOB_INGESTION_ENABLED=false). Use the CLI.",
        )
    threading.Thread(target=_background_run_all, daemon=True).start()
    return {"status": "started"}


# ---------------------------------------------------------------------------
# Jobs: browse, hide/unhide, delete (admin-only; distinct from the
# user-facing search in routers/jobs.py, which already excludes is_hidden).
# ---------------------------------------------------------------------------

@router.get("/jobs", response_model=AdminJobListResponse)
def list_admin_jobs(
    source_id: Optional[UUID] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    hidden: Optional[bool] = Query(default=None),
    q: Optional[str] = Query(default=None, max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _: AuthUser = Depends(require_admin),
    db: Session = Depends(get_db),
):
    stmt = select(Job).options(defer(Job.description))
    if source_id:
        stmt = stmt.where(Job.source_id == source_id)
    if status_filter:
        stmt = stmt.where(Job.status == status_filter)
    if hidden is not None:
        stmt = stmt.where(Job.is_hidden.is_(hidden))
    if q:
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(or_(Job.title.ilike(pattern), Job.company_name.ilike(pattern)))
    total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery())) or 0
    rows = list(db.scalars(
        stmt.order_by(Job.first_seen_at.desc()).limit(limit).offset(offset)
    ))
    names = dict(db.execute(
        select(JobSource.id, JobSource.name).where(JobSource.id.in_({r.source_id for r in rows}))
    ).all())
    items = []
    for r in rows:
        item = AdminJobOut.model_validate(r)
        item.source_name = names.get(r.source_id)
        items.append(item)
    return AdminJobListResponse(items=items, total=total, limit=limit, offset=offset)


@router.patch("/jobs/{job_id}", response_model=AdminJobOut)
def update_job_visibility(
    job_id: UUID, payload: JobVisibilityUpdate,
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    job.is_hidden = payload.is_hidden
    db.commit()
    db.refresh(job)
    out = AdminJobOut.model_validate(job)
    out.source_name = db.scalar(select(JobSource.name).where(JobSource.id == job.source_id))
    return out


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_job(job_id: UUID, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    delete_job(db, job)


@router.post("/job-sources/{source_id}/hide-jobs")
def hide_source_jobs(
    source_id: UUID, hidden: bool = Query(default=True),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    """Bulk hide (default) or unhide every job belonging to one source."""
    source = db.get(JobSource, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Job source not found.")
    affected = set_jobs_hidden_for_source(db, source_id, hidden)
    return {"source_id": source_id, "hidden": hidden, "jobs_affected": affected}
