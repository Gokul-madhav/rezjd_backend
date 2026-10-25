"""Admin-only job source management and ingestion monitoring.

Protected by the existing ``require_admin`` dependency (server-side allowlist
or trusted custom claim). Ordinary users get 403.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import config
from app.auth import AuthUser, require_admin
from app.db.job_models import Job, JobIngestionRun, JobSource
from app.db.session import session_scope
from app.deps import get_db
from app.rate_limit import user_rate_limit
from app.schemas.jobs import (
    CareerSitePreviewJob,
    CareerSitePreviewOut,
    CareerSitePreviewRequest,
    IngestionRunOut,
    JobSourceCreate,
    JobSourceOut,
    JobSourceUpdate,
)
from app.services.jobs.base_connector import ConnectorConfigError, ConnectorFetchError
from app.services.jobs.career_site_connector import collect_career_site
from app.services.jobs.ingestion_service import (
    IngestionInProgress,
    create_source,
    run_ingestion,
    stale_days_for,
    start_run,
)
from app.services.jobs.source_registry import get_connector, supported_providers

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin-jobs"])


def _source_out(db: Session, source: JobSource, counts: Optional[dict] = None) -> JobSourceOut:
    out = JobSourceOut.model_validate(source)
    c = (counts or {}).get(source.id)
    if c is None:
        row = db.execute(
            select(func.count(), func.sum(case((Job.status == "active", 1), else_=0)))
            .where(Job.source_id == source.id)
        ).one()
        c = (row[0] or 0, row[1] or 0)
    out.total_jobs, out.active_jobs = int(c[0]), int(c[1])
    out.stale_days = stale_days_for(source)
    return out


@router.get("/job-sources/providers")
def list_providers(_: AuthUser = Depends(require_admin)) -> dict:
    return {"providers": supported_providers()}


@router.get("/job-sources", response_model=list[JobSourceOut])
def list_sources(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)):
    sources = list(db.scalars(select(JobSource).order_by(JobSource.name)))
    counts = {
        sid: (total, active) for sid, total, active in db.execute(
            select(Job.source_id, func.count(), func.sum(case((Job.status == "active", 1), else_=0)))
            .group_by(Job.source_id)
        )
    }
    return [_source_out(db, s, {s.id: counts.get(s.id, (0, 0))}) for s in sources]


@router.post("/job-sources", response_model=JobSourceOut, status_code=status.HTTP_201_CREATED)
def add_source(
    payload: JobSourceCreate, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
):
    try:
        source = create_source(
            db, name=payload.name, provider=payload.provider,
            configuration=payload.configuration, is_enabled=payload.is_enabled,
        )
    except ConnectorConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="A source with this provider and name exists.") from exc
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
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="A source with this provider and name exists.") from exc
    db.refresh(source)
    return _source_out(db, source)


def _background_ingest(source_id: UUID, run_id: UUID) -> None:
    try:
        with session_scope() as db:
            source = db.get(JobSource, source_id)
            run = db.get(JobIngestionRun, run_id)
            if source is not None and run is not None:
                run_ingestion(db, source, trigger="admin", run=run)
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
    try:
        run = start_run(db, source, "admin")
    except IngestionInProgress as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    threading.Thread(target=_background_ingest, args=(source.id, run.id), daemon=True).start()
    out = IngestionRunOut.model_validate(run)
    out.source_name = source.name
    return out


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
    _: AuthUser = Depends(require_admin),
    db: Session = Depends(get_db),
):
    stmt = select(JobIngestionRun, JobSource.name).join(JobSource, JobSource.id == JobIngestionRun.source_id)
    if source_id:
        stmt = stmt.where(JobIngestionRun.source_id == source_id)
    out = []
    for run, name in db.execute(stmt.order_by(JobIngestionRun.started_at.desc()).limit(limit)):
        item = IngestionRunOut.model_validate(run)
        item.source_name = name
        out.append(item)
    return out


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
