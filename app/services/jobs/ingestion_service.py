"""Idempotent job ingestion: fetch -> normalize -> dedupe -> upsert -> expire.

Guarantees:
* Running the same source twice creates no duplicates (unique
  ``(source_id, external_id)`` + :class:`DuplicateResolver`).
* A failed fetch never expires jobs and never deletes data.
* Jobs are expired only after a *successful complete* fetch when they have
  not been seen for ``stale_days`` (per source, configurable), or when an
  explicit application deadline has passed.
* ``first_seen_at`` and saved-job relationships are preserved on update.
"""
from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

import httpx
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import config
from app.db.job_models import Job, JobIngestionRun, JobSkill, JobSource, SavedJob
from app.db.models import Skill
from app.services.career import get_or_create_skill, normalize_skill_name
from app.services.jobs.base_connector import (
    ConnectorConfigError,
    ConnectorFetchError,
    InvalidJobRecord,
    NormalizedJob,
)
from app.services.jobs.deduplication import DuplicateResolver
from app.services.jobs.source_registry import get_connector

logger = logging.getLogger(__name__)

# Fields copied from NormalizedJob onto Job when content changes.
_JOB_FIELDS = (
    "external_id", "title", "company_name", "company_website", "company_logo_url",
    "application_url", "canonical_url", "description", "description_text",
    "employment_type", "employment_type_raw", "workplace_type", "location", "city",
    "country", "salary_min", "salary_max", "salary_currency", "salary_period",
    "experience_min_years", "experience_max_years", "seniority_level", "department",
    "required_skills", "preferred_skills", "education_requirements", "posted_at",
    "application_deadline", "content_hash", "normalized_company_key",
    "normalized_title_key", "normalized_location_key",
)
_RUN_STALE_AFTER = timedelta(hours=2)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class IngestionInProgress(RuntimeError):
    pass


def stale_days_for(source: JobSource) -> int:
    configured = (source.configuration or {}).get("stale_days")
    if isinstance(configured, int) and 1 <= configured <= 365:
        return configured
    try:
        return get_connector(source.provider).default_stale_days
    except ConnectorConfigError:
        return config.JOB_STALE_DAYS_DEFAULT


def start_run(db: Session, source: JobSource, trigger: str) -> JobIngestionRun:
    """Create a ``running`` run, refusing if one is already active for the source."""
    cutoff = utcnow() - _RUN_STALE_AFTER
    active = db.scalar(
        select(JobIngestionRun).where(
            JobIngestionRun.source_id == source.id,
            JobIngestionRun.status == "running",
            JobIngestionRun.started_at >= cutoff,
        )
    )
    if active is not None:
        raise IngestionInProgress("An ingestion run is already in progress for this source.")
    run = JobIngestionRun(source_id=source.id, status="running", trigger=trigger, started_at=utcnow())
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def _ensure_skills(db: Session, names: set[str], cache: dict[str, uuid.UUID]) -> None:
    """Resolve skill names to catalog ids with one query (plus inserts for new ones)."""
    wanted = {normalize_skill_name(n): n for n in names if normalize_skill_name(n)}
    missing = [k for k in wanted if k not in cache and len(k) <= 100]
    if missing:
        for sid, norm in db.execute(select(Skill.id, Skill.normalized_name).where(Skill.normalized_name.in_(missing))):
            cache[norm] = sid
    for norm in missing:
        if norm not in cache:
            try:
                cache[norm] = get_or_create_skill(db, wanted[norm]).id
            except ValueError:
                continue


def _sync_skills(db: Session, pairs: list[tuple[Job, NormalizedJob]], cache: dict[str, uuid.UUID],
                 *, new_jobs: bool) -> None:
    if not pairs:
        return
    _ensure_skills(db, {n for _, i in pairs for n in i.required_skills + i.preferred_skills}, cache)
    existing: dict[uuid.UUID, dict[uuid.UUID, JobSkill]] = defaultdict(dict)
    if not new_jobs:
        for link in db.scalars(select(JobSkill).where(JobSkill.job_id.in_([j.id for j, _ in pairs]))):
            existing[link.job_id][link.skill_id] = link
    for job, item in pairs:
        wanted: dict[uuid.UUID, str] = {}
        for names, skill_type in ((item.required_skills, "required"), (item.preferred_skills, "preferred")):
            for name in names[:60]:
                sid = cache.get(normalize_skill_name(name))
                if sid is not None:
                    wanted.setdefault(sid, skill_type)
        current = existing.get(job.id, {})
        for sid, skill_type in wanted.items():
            link = current.get(sid)
            if link is None:
                db.add(JobSkill(job_id=job.id, skill_id=sid, skill_type=skill_type))
            elif link.skill_type != skill_type:
                link.skill_type = skill_type
        for sid, link in current.items():
            if sid not in wanted:
                db.delete(link)


def _apply(job: Job, item: NormalizedJob) -> None:
    for name in _JOB_FIELDS:
        setattr(job, name, getattr(item, name))
    job.last_updated_at = item.last_updated_at or utcnow()


def _new_job(source: JobSource, item: NormalizedJob, now: datetime) -> Job:
    job = Job(id=uuid.uuid4(), source_id=source.id, first_seen_at=now, last_seen_at=now, status="active")
    _apply(job, item)
    return job


def _upsert_batch(
    db: Session, source: JobSource, batch: list[NormalizedJob], now: datetime, counts: dict,
    errors: list, skill_cache: dict[str, uuid.UUID],
) -> list[uuid.UUID]:
    """Upsert one batch with a bounded number of round trips."""
    resolver = DuplicateResolver(db, source.id, batch)
    pending: list[tuple[Job, NormalizedJob]] = []
    pending_ids: set[uuid.UUID] = set()
    changed: list[tuple[Job, NormalizedJob]] = []
    seen_ids: list[uuid.UUID] = []

    for item in batch:
        job = resolver.resolve(item).job
        if job is None:
            job = _new_job(source, item, now)
            pending.append((job, item))
            pending_ids.add(job.id)
            resolver.remember(job)
            continue
        if job.id in pending_ids or job.source_id != source.id:
            # Duplicate of a listing created earlier in this batch, or one first
            # listed by another source: keep that provenance, record it was seen.
            if job.id not in pending_ids:
                seen_ids.append(job.id)
            counts["skipped"] += 1
            continue
        seen_ids.append(job.id)
        reactivated = job.status in ("expired", "removed")
        if reactivated:
            job.status = "active"
            job.status_changed_at = now
        if job.content_hash != item.content_hash:
            _apply(job, item)
            changed.append((job, item))
            counts["updated"] += 1
        elif reactivated:
            counts["updated"] += 1
        else:
            counts["unchanged"] += 1

    if seen_ids:
        db.execute(
            update(Job).where(Job.id.in_(seen_ids)).values(last_seen_at=now)
            .execution_options(synchronize_session="evaluate")
        )

    inserted: list[tuple[Job, NormalizedJob]] = []
    if pending:
        try:
            with db.begin_nested():
                db.add_all([j for j, _ in pending])
                db.flush()
            inserted = pending
        except IntegrityError:
            # Fall back to row-by-row so one conflicting record cannot sink the batch.
            for job, item in pending:
                fresh = _new_job(source, item, now)
                try:
                    with db.begin_nested():
                        db.add(fresh)
                        db.flush()
                    inserted.append((fresh, item))
                except IntegrityError:
                    counts["skipped"] += 1
                    errors.append(f"{item.external_id}: integrity conflict")
    counts["created"] += len(inserted)

    _sync_skills(db, inserted, skill_cache, new_jobs=True)
    _sync_skills(db, changed, skill_cache, new_jobs=False)
    db.commit()
    return [j.id for j, _ in inserted]


def expire_stale_jobs(db: Session, source: JobSource, now: Optional[datetime] = None) -> int:
    """Expire jobs unseen for ``stale_days`` and jobs whose deadline passed."""
    now = now or utcnow()
    cutoff = now - timedelta(days=stale_days_for(source))
    stale = db.execute(
        update(Job)
        .where(Job.source_id == source.id, Job.status == "active", Job.last_seen_at < cutoff)
        .values(status="expired", status_changed_at=now)
        .execution_options(synchronize_session=False)
    ).rowcount or 0
    past_deadline = db.execute(
        update(Job)
        .where(
            Job.source_id == source.id,
            Job.status == "active",
            Job.application_deadline.is_not(None),
            Job.application_deadline < now,
        )
        .values(status="expired", status_changed_at=now)
        .execution_options(synchronize_session=False)
    ).rowcount or 0
    db.commit()
    return stale + past_deadline


def run_ingestion(
    db: Session,
    source: JobSource,
    *,
    trigger: str = "cli",
    run: Optional[JobIngestionRun] = None,
    client: Optional[httpx.Client] = None,
    now: Optional[datetime] = None,
) -> JobIngestionRun:
    """Ingest one source end-to-end and return the finished run record."""
    run = run or start_run(db, source, trigger)
    now = now or utcnow()
    counts = {"created": 0, "updated": 0, "unchanged": 0, "skipped": 0}
    errors: list[str] = []
    created_ids: list[uuid.UUID] = []
    source.last_attempted_at = now
    db.commit()

    try:
        connector = get_connector(source.provider)
        cfg = connector.validate_config(source.configuration or {})
        fetched = connector.fetch_result(cfg, client=client)
        raw_jobs = fetched.records
    except (ConnectorConfigError, ConnectorFetchError) as exc:
        return _finish(db, source, run, "failed", counts, 0, 0, [str(exc)], now)
    except Exception as exc:  # unexpected connector bug: record, never crash the caller
        logger.exception("Unexpected connector failure for source %s", source.id)
        return _finish(db, source, run, "failed", counts, 0, 0, [f"Unexpected error: {type(exc).__name__}"], now)

    run.records_fetched = len(raw_jobs)
    normalized: list[NormalizedJob] = []
    seen_ids: set[str] = set()
    for raw in raw_jobs:
        try:
            item = connector.normalize_job(raw, cfg)
        except InvalidJobRecord as exc:
            counts["skipped"] += 1
            errors.append(str(exc))
            continue
        except Exception as exc:
            counts["skipped"] += 1
            errors.append(f"Normalization error: {type(exc).__name__}")
            continue
        if item.external_id and item.external_id in seen_ids:
            counts["skipped"] += 1
            continue
        if item.external_id:
            seen_ids.add(item.external_id)
        normalized.append(item)

    size = config.JOB_INGESTION_BATCH_SIZE
    skill_cache: dict[str, uuid.UUID] = {}
    for start in range(0, len(normalized), size):
        batch = normalized[start:start + size]
        try:
            created_ids.extend(_upsert_batch(db, source, batch, now, counts, errors, skill_cache))
        except Exception as exc:
            db.rollback()
            logger.exception("Batch upsert failed for source %s", source.id)
            counts["skipped"] += len(batch)
            errors.append(f"Batch failed: {type(exc).__name__}")

    if fetched.config_updates:
        source = db.merge(source)
        source.configuration = {**(source.configuration or {}), **fetched.config_updates}

    expired = 0
    if fetched.complete:
        expired = expire_stale_jobs(db, source, now)

    status = "succeeded" if not errors else "partial"
    notes = [n for n in fetched.notes if n]
    finished = _finish(db, source, run, status, counts, len(raw_jobs), expired, errors, now, notes)

    if created_ids:
        try:
            from app.services.jobs.recommendation_service import create_job_alerts

            create_job_alerts(db, created_ids)
        except Exception:
            db.rollback()
            logger.exception("Job alert generation failed (ingestion result unaffected)")
    return finished


def _finish(
    db: Session,
    source: JobSource,
    run: JobIngestionRun,
    status: str,
    counts: dict,
    fetched: int,
    expired: int,
    errors: list[str],
    now: datetime,
    notes: Optional[list[str]] = None,
) -> JobIngestionRun:
    run = db.merge(run)
    source = db.merge(source)
    run.notes = ("\n".join(dict.fromkeys(notes or [])))[:4000] or None
    run.status = status
    run.completed_at = utcnow()
    run.records_fetched = fetched
    run.records_created = counts["created"]
    run.records_updated = counts["updated"]
    run.records_unchanged = counts["unchanged"]
    run.records_skipped = counts["skipped"]
    run.records_expired = expired
    run.error_count = len(errors)
    summary = "; ".join(dict.fromkeys(errors))[:4000] or None
    run.error_summary = summary
    if status == "failed":
        source.last_error_summary = (summary or "Ingestion failed.")[:2000]
    else:
        source.last_successful_at = now
        source.last_error_summary = summary[:2000] if summary else None
    db.commit()
    db.refresh(run)
    return run


def purge_old_records(db: Session, now: Optional[datetime] = None) -> dict[str, int]:
    """Retention: delete long-expired jobs nobody saved, and old run logs."""
    now = now or utcnow()
    job_cutoff = now - timedelta(days=config.JOB_RETENTION_DAYS)
    saved = select(SavedJob.job_id)
    jobs_deleted = db.execute(
        delete(Job)
        .where(
            Job.status != "active",
            Job.status_changed_at.is_not(None),
            Job.status_changed_at < job_cutoff,
            Job.id.not_in(saved),
        )
        .execution_options(synchronize_session=False)
    ).rowcount or 0
    run_cutoff = now - timedelta(days=config.INGESTION_RUN_RETENTION_DAYS)
    runs_deleted = db.execute(
        delete(JobIngestionRun)
        .where(JobIngestionRun.started_at < run_cutoff)
        .execution_options(synchronize_session=False)
    ).rowcount or 0
    db.commit()
    return {"jobs_deleted": jobs_deleted, "runs_deleted": runs_deleted}


def create_source(
    db: Session, *, name: str, provider: str, configuration: dict[str, Any], is_enabled: bool = True
) -> JobSource:
    connector = get_connector(provider)
    cfg = connector.validate_config(configuration or {})
    source = JobSource(
        name=name.strip()[:200],
        provider=connector.provider,
        source_type=connector.source_type,
        base_url=connector.endpoint(cfg),
        configuration=cfg,
        is_enabled=is_enabled,
    )
    db.add(source)
    db.commit()
    db.refresh(source)
    return source


def enabled_sources(db: Session) -> Iterable[JobSource]:
    return list(db.scalars(select(JobSource).where(JobSource.is_enabled.is_(True)).order_by(JobSource.name)))
