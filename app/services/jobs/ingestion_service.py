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
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import config
from app.db.job_models import (
    SCHEDULER_SETTING_ID,
    Job,
    JobIngestionRun,
    JobSkill,
    JobSource,
    Notification,
    SavedJob,
    SchedulerSetting,
)
from app.db.models import Skill, User
from app.services import storage
from app.services.career import get_or_create_skill, normalize_skill_name
from app.services.jobs.base_connector import (
    ConnectorConfigError,
    ConnectorFetchError,
    InvalidJobRecord,
    NormalizedJob,
)
from app.services.jobs.deduplication import DuplicateResolver
from app.services.jobs.failure_classifier import (
    STATUS_ACTIVE,
    FAILURE_LIMIT,
    HUMAN_LABELS,
    STATUS_BLOCKED,
    FailureClass,
    breaker_decision,
    classify_exception,
    in_cooldown,
)
from app.services.jobs.run_control import QUEUED, STOPPED_BY_ADMIN, RunCheckpoint, RunStopped
from app.services.jobs.source_registry import get_connector

logger = logging.getLogger(__name__)

# Fields copied from NormalizedJob onto Job when content changes.
# ``description`` (HTML) is handled separately by _apply_description, since
# it may be offloaded to R2 instead of stored inline.
_JOB_FIELDS = (
    "external_id", "title", "company_name", "company_website", "company_logo_url",
    "application_url", "canonical_url", "description_text",
    "employment_type", "employment_type_raw", "workplace_type", "location", "city",
    "country", "salary_min", "salary_max", "salary_currency", "salary_period",
    "experience_min_years", "experience_max_years", "seniority_level", "department",
    "required_skills", "preferred_skills", "education_requirements", "posted_at",
    "application_deadline", "content_hash", "normalized_company_key",
    "normalized_title_key", "normalized_location_key",
)
_RUN_STALE_AFTER = timedelta(hours=2)
_LAST_SEEN_TOUCH_THROTTLE = timedelta(hours=config.JOB_LAST_SEEN_TOUCH_THROTTLE_HOURS)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class IngestionInProgress(RuntimeError):
    pass


def mark_orphaned_runs_failed(db: Session) -> int:
    """Fail any run a previous scraper engine left marked "running".

    Only one engine works on a database at a time, so when an engine takes
    over the lease nobody can still be working on those rows. Left alone they
    mislead the admin UI (look stuck forever) and block new runs for up to
    _RUN_STALE_AFTER via start_run()'s guard. Queued runs are kept: they are
    waiting for an engine, not orphaned by one.
    """
    result = db.execute(
        update(JobIngestionRun)
        .where(
            JobIngestionRun.status == "running",
            or_(JobIngestionRun.failure_class.is_(None), JobIngestionRun.failure_class != QUEUED),
        )
        .values(
            status="failed", completed_at=utcnow(), error_count=1,
            error_summary="Interrupted by a scraper restart before this run could finish.",
        )
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return result.rowcount or 0


def stale_days_for(source: JobSource) -> int:
    configured = (source.configuration or {}).get("stale_days")
    if isinstance(configured, int) and 1 <= configured <= 365:
        return configured
    try:
        return get_connector(source.provider).default_stale_days
    except ConnectorConfigError:
        return config.JOB_STALE_DAYS_DEFAULT


def start_run(db: Session, source: JobSource, trigger: str, *, queued: bool = False) -> JobIngestionRun:
    """Create a ``running`` run, refusing if one is already active for the source.

    ``queued`` leaves it for the scraper engine to pick up (see claim_queued_run).
    """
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
    if queued:
        run.failure_class = QUEUED
        run.notes = "Waiting for the scraper engine to pick this up."
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def has_queued_run(db: Session) -> bool:
    return db.scalar(
        select(JobIngestionRun.id)
        .where(JobIngestionRun.status == "running", JobIngestionRun.failure_class == QUEUED).limit(1)
    ) is not None


def claim_queued_run(db: Session) -> Optional[JobIngestionRun]:
    """Take the oldest queued run, or None. Safe if two engines race for it."""
    # Nobody expects a click from hours ago to start scraping now.
    db.execute(
        update(JobIngestionRun)
        .where(JobIngestionRun.status == "running", JobIngestionRun.failure_class == QUEUED,
               JobIngestionRun.started_at < utcnow() - _RUN_STALE_AFTER)
        .values(status="failed", failure_class=FailureClass.UNKNOWN_ERROR.value, completed_at=utcnow(),
                error_count=1, error_summary="No scraper engine was running to pick this up.")
        .execution_options(synchronize_session=False)
    )
    db.commit()
    while True:
        run_id = db.scalar(
            select(JobIngestionRun.id)
            .where(JobIngestionRun.status == "running", JobIngestionRun.failure_class == QUEUED)
            .order_by(JobIngestionRun.started_at).limit(1)
        )
        if run_id is None:
            return None
        claimed = db.execute(
            update(JobIngestionRun)
            .where(JobIngestionRun.id == run_id, JobIngestionRun.failure_class == QUEUED)
            .values(failure_class=None, notes=None, started_at=utcnow())
            .execution_options(synchronize_session=False)
        ).rowcount
        db.commit()
        if claimed:
            run = db.get(JobIngestionRun, run_id)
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


def _apply_description(job: Job, item: NormalizedJob) -> None:
    """Store the HTML description in Postgres, and also in R2 when available.

    Postgres always keeps a copy, so a missing or unreachable R2 object can
    never leave a job without a description. A previously uploaded object is
    deleted when the HTML changes or disappears, so nothing is orphaned.
    """
    previous_key = job.description_html_r2_key
    html = item.description
    if not html:
        # The listing came without HTML (e.g. the detail request was skipped
        # or failed) but the text is the same as what we hold: keep the stored
        # HTML rather than wiping a good description.
        same_text = bool(item.description_text) and item.description_text == job.description_text
        if same_text and (job.description or job.description_html_r2_key):
            return
        job.description = None
        job.description_html_r2_key = None
    else:
        job.description = html
        job.description_html_r2_key = storage.put_job_description_html(job.id, html)
    if previous_key and previous_key != job.description_html_r2_key:
        storage.delete_job_description_html(previous_key)


def _apply(job: Job, item: NormalizedJob) -> None:
    for name in _JOB_FIELDS:
        setattr(job, name, getattr(item, name))
    _apply_description(job, item)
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
        # Only rewrite rows whose last_seen_at is actually stale - re-touching
        # every active job on every run bloats Postgres with dead tuples
        # (MVCC) for no information gain, since stale_days_for() is always
        # well above this throttle window.
        # No code after this re-reads last_seen_at off an in-memory Job for
        # these ids, so skip ORM session sync (also avoids the datetime
        # comparison above going through SQLAlchemy's Python-side evaluator).
        db.execute(
            update(Job)
            .where(Job.id.in_(seen_ids), Job.last_seen_at <= now - _LAST_SEEN_TOUCH_THROTTLE)
            .values(last_seen_at=now)
            .execution_options(synchronize_session=False)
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


def _known_detailed_descriptions(db: Session, source: JobSource) -> dict[str, dict[str, Optional[str]]]:
    """Already-stored {external_id: {description, description_text}} for jobs
    of this source that have a real description - handed to a connector so
    it can skip a redundant per-job detail request for a job it already
    fully has, reusing this instead of fetching nothing and losing the data.
    """
    # Read straight from Postgres: downloading every R2 object here meant one
    # request per stored job on every run (~12k for a large aggregator source).
    known: dict[str, dict[str, Optional[str]]] = {}
    rows = db.execute(
        select(Job.external_id, Job.description, Job.description_text, Job.description_html_r2_key).where(
            Job.source_id == source.id,
            Job.external_id.is_not(None),
            Job.description_text.is_not(None),
        )
    )
    for external_id, html, text, r2_key in rows:
        if not html and r2_key:
            # HTML only exists in R2 (older rows): let the connector fetch the
            # detail again instead of downloading it here.
            continue
        known[external_id] = {"description": html, "description_text": text}
    return known


def _normalize_and_upsert_raw(
    db: Session, source: JobSource, connector, cfg: dict[str, Any], raw_items: list[dict[str, Any]],
    now: datetime, counts: dict, errors: list[str], seen_external_ids: set[str],
    skill_cache: dict[str, uuid.UUID], skip_posted_before: Optional[datetime] = None,
) -> list[uuid.UUID]:
    """Normalize one chunk of raw connector records and upsert it.

    ``seen_external_ids`` is shared across every call for one run (not just
    this chunk), so a duplicate external_id arriving on a later page/batch
    is still caught the same way a single-shot fetch would have caught it.
    """
    normalized: list[NormalizedJob] = []
    for raw in raw_items:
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
        if item.external_id and item.external_id in seen_external_ids:
            counts["skipped"] += 1
            continue
        if _posted_before(item.posted_at, skip_posted_before):
            # Would only be deleted again by the max-age sweep - don't save it.
            counts["skipped"] += 1
            continue
        if item.external_id:
            seen_external_ids.add(item.external_id)
        normalized.append(item)

    created_ids: list[uuid.UUID] = []
    size = config.JOB_INGESTION_BATCH_SIZE
    for start in range(0, len(normalized), size):
        batch = normalized[start:start + size]
        try:
            created_ids.extend(_upsert_batch(db, source, batch, now, counts, errors, skill_cache))
        except Exception as exc:
            db.rollback()
            logger.exception("Batch upsert failed for source %s", source.id)
            counts["skipped"] += len(batch)
            errors.append(f"Batch failed: {type(exc).__name__}")
    return created_ids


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
    # With the admin's auto-cleanup on, don't save jobs the next sweep would
    # only delete again.
    skip_posted_before = auto_cleanup_cutoff(db, now)
    errors: list[str] = []
    created_ids: list[uuid.UUID] = []
    source.last_attempted_at = now
    db.commit()

    seen_external_ids: set[str] = set()
    skill_cache: dict[str, uuid.UUID] = {}

    def _on_progress(count: int, note: Optional[str] = None) -> None:
        # Best-effort: a progress-commit failure must never fail the whole
        # run just because the admin UI couldn't get a live number. ``note``
        # covers progress that doesn't move the count, e.g. a slow per-job
        # description fetch after every job has already been discovered.
        # Folding in how many have actually been *saved* so far (when
        # on_batch is in play) is what makes the log trustworthy, not just
        # busy-looking - a climbing "discovered" count on its own doesn't
        # tell the admin anything actually landed in the database yet.
        try:
            run.records_fetched = count
            saved = counts["created"] + counts["updated"]
            parts = [p for p in (note, f"Saved so far: {saved} ({counts['created']} new, {counts['updated']} updated).") if p]
            run.notes = " | ".join(parts)[:4000]
            db.commit()
        except Exception:
            db.rollback()
            logger.exception("Failed to persist live progress for run %s", run.id)

    def _on_batch(raw_items: list[dict[str, Any]]) -> None:
        # Persist each page's jobs immediately rather than waiting for the
        # whole run to finish - a later failure (exhausted 429 retries, a
        # restart, anything) then never loses already-fetched work.
        try:
            created_ids.extend(
                _normalize_and_upsert_raw(
                    db, source, connector, cfg, raw_items, now, counts, errors,
                    seen_external_ids, skill_cache, skip_posted_before,
                )
            )
        except Exception:
            logger.exception("Incremental batch upsert failed for source %s", source.id)

    def _on_pause_change(paused: bool) -> None:
        _on_progress(
            run.records_fetched or 0,
            "Paused by an admin - press Resume to continue." if paused else "Resumed by an admin.",
        )

    checkpoint = RunCheckpoint(run.id, _on_pause_change)

    try:
        checkpoint()
        connector = get_connector(source.provider)
        cfg = connector.validate_config(source.configuration or {})
        if source.provider == "hiringcafe":
            # One HiringCafe request per job just to re-fetch a description
            # we already have is the dominant source of its request volume
            # (and 429s) on a recurring scrape - hand the connector what it
            # already knows so it can skip those and reuse this instead.
            cfg["_known_detailed"] = _known_detailed_descriptions(db, source)
        stored_validators = (source.configuration or {}).get("_http_validators")
        if isinstance(stored_validators, dict) and stored_validators:
            # Lets a connector make a conditional request (ETag / Last-Modified).
            cfg["_http_validators"] = dict(stored_validators)
        # Connectors that make many requests (hiringcafe) call this between
        # them so an admin can pause or stop the run part-way.
        cfg["_checkpoint"] = checkpoint
        fetched = connector.fetch_result(cfg, client=client, on_progress=_on_progress, on_batch=_on_batch)
        raw_jobs = fetched.records
        checkpoint()
    except RunStopped:
        return _finish_stopped(db, source, run, counts, errors)
    except (ConnectorConfigError, ConnectorFetchError) as exc:
        return _finish_after_partial_fetch(
            db, source, run, counts, errors, [str(exc)], now,
            failure_class=classify_exception(exc), retry_after=getattr(exc, "retry_after", None),
        )
    except Exception as exc:  # unexpected connector bug: record, never crash the caller
        logger.exception("Unexpected connector failure for source %s", source.id)
        return _finish_after_partial_fetch(
            db, source, run, counts, errors, [f"Unexpected error: {type(exc).__name__}"], now,
            failure_class=classify_exception(exc), retry_after=getattr(exc, "retry_after", None),
        )

    if fetched.not_modified:
        # The feed is byte-for-byte what we already ingested: nothing to
        # upsert. Every active job is still listed, so refresh last_seen_at
        # (throttled) to keep it from drifting towards expiry.
        db.execute(
            update(Job)
            .where(Job.source_id == source.id, Job.status == "active",
                   Job.last_seen_at <= now - _LAST_SEEN_TOUCH_THROTTLE)
            .values(last_seen_at=now)
            .execution_options(synchronize_session=False)
        )
        db.commit()
        return _finish(db, source, run, "succeeded", counts, 0, 0, errors, now,
                       [n for n in fetched.notes if n])

    run.records_fetched = len(raw_jobs)
    # hiringcafe already normalized and upserted every job incrementally via
    # _on_batch above (one page at a time, as it was fetched) - doing it
    # again here would double-process (and double-count) every job.
    # Every other connector returns everything in one shot and still uses
    # this single bulk pass, unchanged.
    if source.provider != "hiringcafe":
        created_ids.extend(
            _normalize_and_upsert_raw(
                db, source, connector, cfg, raw_jobs, now, counts, errors, seen_external_ids, skill_cache,
                skip_posted_before,
            )
        )

    if fetched.config_updates:
        updates = dict(fetched.config_updates)
        if errors:
            # Never remember "unchanged" validators for a run that lost
            # records: the next run must download and retry the full feed.
            updates["_http_validators"] = {}
        source = db.merge(source)
        source.configuration = {**(source.configuration or {}), **updates}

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


def _finish_stopped(
    db: Session, source: JobSource, run: JobIngestionRun, counts: dict, errors: list[str],
) -> JobIngestionRun:
    """Finish a run an admin stopped. Jobs already saved stay saved; nothing
    is expired (the listing was not fully read) and the source's health /
    circuit breaker is left untouched - stopping is not a source failure.
    """
    run = db.merge(run)
    saved = counts["created"] + counts["updated"]
    run.status = "partial" if saved else "failed"
    run.failure_class = STOPPED_BY_ADMIN
    run.completed_at = utcnow()
    run.records_created = counts["created"]
    run.records_updated = counts["updated"]
    run.records_unchanged = counts["unchanged"]
    run.records_skipped = counts["skipped"]
    run.records_expired = 0
    run.error_count = len(errors)
    run.error_summary = "; ".join(dict.fromkeys(errors))[:4000] or None
    stopped_note = f"Stopped by an admin. {saved} job(s) saved before stopping."
    run.notes = "\n".join(p for p in (run.notes, stopped_note) if p)[-4000:]
    db.commit()
    db.refresh(run)
    logger.info("Run %s stopped by an admin (%d saved)", run.id, saved)
    return run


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
    failure_class: Optional[FailureClass] = None,
    retry_after: Optional[float] = None,
) -> JobIngestionRun:
    run = db.merge(run)
    source = db.merge(source)
    if failure_class is None:
        failure_class = FailureClass.UNKNOWN_ERROR if status == "failed" else FailureClass.SUCCESS
    run.failure_class = failure_class.value
    was_blocked = source.source_status == STATUS_BLOCKED
    _apply_breaker(source, failure_class, now, retry_after, made_progress=status == "partial")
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
    if source.source_status == STATUS_BLOCKED and not was_blocked:
        _notify_source_stopped(db, source)
    db.refresh(run)
    return run


def _notify_source_stopped(db: Session, source: JobSource) -> None:
    """Tell the configured admins, in the app, that a source stopped. Never raises."""
    logger.error(
        "Job source %s (%s) stopped after %s failure(s) in a row: %s",
        source.name, source.id, source.consecutive_failures, source.last_failure_class,
    )
    try:
        admins = db.scalars(select(User).where(or_(
            User.firebase_uid.in_(config.ADMIN_UIDS),
            func.lower(User.email).in_(config.ADMIN_EMAILS),
        )))
        reason = HUMAN_LABELS[FailureClass(source.last_failure_class)]
        for admin in admins:
            db.add(Notification(
                user_id=admin.id, type="scraper_stopped",
                title=f"Scraper stopped: {source.name}"[:200],
                message=(
                    f"Failed {source.consecutive_failures} time(s) in a row. Reason: {reason}. "
                    "It will not run on schedule until you check it and reset it in "
                    "Admin > Source health."
                ),
            ))
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Could not notify admins that source %s stopped", source.id)


#: Providers whose own connector manages pacing/cooldowns. A single 403 or
#: 429 does not park them, but FAILURE_LIMIT failed runs in a row still do.
BREAKER_EXEMPT_PROVIDERS = frozenset({"hiringcafe"})


def _apply_breaker(source: JobSource, failure_class: FailureClass, now: datetime,
                   retry_after: Optional[float], *, made_progress: bool = False) -> None:
    """Update a source's health after a run (the per-source circuit breaker).

    Success closes the breaker. A failure records its class, counts it and
    sets ``cooldown_until``; access denials and bot challenges mark the source
    ``blocked`` so it waits for a person instead of being retried.
    """
    if failure_class == FailureClass.SUCCESS:
        source.source_status = STATUS_ACTIVE
        source.consecutive_failures = 0
        source.last_failure_class = None
        source.cooldown_until = None
        return
    source.consecutive_failures = (source.consecutive_failures or 0) + 1
    source.last_failure_at = now
    source.last_failure_class = failure_class.value
    if source.provider in BREAKER_EXEMPT_PROVIDERS:
        if made_progress:
            # Cut short, but it saved jobs first: that breaks the streak.
            source.consecutive_failures = 0
        elif source.consecutive_failures >= FAILURE_LIMIT:
            source.source_status = STATUS_BLOCKED
        return
    decision = breaker_decision(failure_class, source.consecutive_failures, retry_after)
    source.source_status = decision.status
    source.cooldown_until = now + decision.cooldown if decision.cooldown else None


def source_is_runnable(source: JobSource, now: Optional[datetime] = None) -> tuple[bool, str]:
    """Whether a fetch may be attempted right now, and why not."""
    now = now or utcnow()
    if in_cooldown(source.cooldown_until, now):
        return False, (
            f"This source is cooling down until {source.cooldown_until:%Y-%m-%d %H:%M} UTC "
            f"after: {source.last_failure_class or 'a failure'}."
        )
    return True, ""


def reset_source_health(db: Session, source: JobSource) -> JobSource:
    """Admin action: close the breaker so the source can be tried again."""
    source.source_status = STATUS_ACTIVE
    source.consecutive_failures = 0
    source.cooldown_until = None
    db.commit()
    db.refresh(source)
    return source


def _finish_after_partial_fetch(
    db: Session, source: JobSource, run: JobIngestionRun, counts: dict, errors: list[str],
    new_errors: list[str], now: datetime, *, failure_class: Optional[FailureClass] = None,
    retry_after: Optional[float] = None,
) -> JobIngestionRun:
    """Finish a run whose fetch failed outright (bad config, exhausted
    retries, an unexpected bug) - but credit whatever on_batch already saved
    before that happened instead of reporting a total loss. ``run.records_
    fetched`` already reflects the discovery count at the point of failure
    (kept live via on_progress), so it's used as-is rather than 0.
    """
    saved = counts["created"] + counts["updated"]
    status = "partial" if saved else "failed"
    return _finish(
        db, source, run, status, counts, run.records_fetched or 0, 0, [*errors, *new_errors], now,
        failure_class=failure_class or FailureClass.UNKNOWN_ERROR, retry_after=retry_after,
    )


_MAX_AGE_CHUNK = 500


def auto_cleanup_cutoff(db: Session, now: datetime) -> Optional[datetime]:
    """The admin's auto-cleanup cutoff, or None while auto-cleanup is off."""
    settings = db.get(SchedulerSetting, SCHEDULER_SETTING_ID)
    if settings is None or not settings.cleanup_enabled:
        return None
    return now - timedelta(days=settings.cleanup_max_age_days)


def _posted_before(posted_at: Optional[datetime], cutoff: Optional[datetime]) -> bool:
    if cutoff is None or posted_at is None:
        return False
    if posted_at.tzinfo is None:
        posted_at = posted_at.replace(tzinfo=timezone.utc)
    return posted_at < cutoff


def _old_job_condition(cutoff: datetime):
    # Age = posted date, falling back to when RezJd first saw the job.
    return (
        func.coalesce(Job.posted_at, Job.first_seen_at) < cutoff,
        Job.id.not_in(select(SavedJob.job_id)),
    )


def count_jobs_older_than(db: Session, days: int, now: Optional[datetime] = None) -> int:
    """How many jobs a cleanup with this age threshold would delete."""
    cutoff = (now or utcnow()) - timedelta(days=days)
    return db.scalar(select(func.count()).select_from(Job).where(*_old_job_condition(cutoff))) or 0


def delete_jobs_older_than(db: Session, days: int, now: Optional[datetime] = None) -> int:
    """Delete every job older than ``days`` unless a user saved it. Returns the count."""
    if days < 1:
        raise ValueError("days must be at least 1")
    cutoff = (now or utcnow()) - timedelta(days=days)
    condition = _old_job_condition(cutoff)
    # Work in short chunks: each chunk's rows are deleted and committed (so no
    # long-held transaction or lock), then its R2 objects are removed in one
    # bulk request instead of one network round trip per job.
    deleted = 0
    while True:
        rows = db.execute(
            select(Job.id, Job.description_html_r2_key).where(*condition).limit(_MAX_AGE_CHUNK)
        ).all()
        if not rows:
            break
        ids = [r[0] for r in rows]
        deleted += db.execute(
            delete(Job).where(Job.id.in_(ids)).execution_options(synchronize_session=False)
        ).rowcount or 0
        db.commit()
        storage.delete_job_description_html_many(r[1] for r in rows)
        if len(rows) < _MAX_AGE_CHUNK:
            break
    if deleted:
        logger.info("Deleted %s job(s) older than %s day(s)", deleted, days)
    return deleted


def purge_old_records(db: Session, now: Optional[datetime] = None) -> dict[str, int]:
    """Retention: delete long-expired jobs nobody saved, and old run logs."""
    now = now or utcnow()
    job_cutoff = now - timedelta(days=config.JOB_RETENTION_DAYS)
    saved = select(SavedJob.job_id)
    purge_condition = (
        Job.status != "active",
        Job.status_changed_at.is_not(None),
        Job.status_changed_at < job_cutoff,
        Job.id.not_in(saved),
    )
    # Delete each job's R2 object before the row disappears, so storage never
    # accumulates orphans for jobs Postgres no longer knows about.
    r2_keys = list(db.scalars(
        select(Job.description_html_r2_key).where(*purge_condition, Job.description_html_r2_key.is_not(None))
    ))
    for key in r2_keys:
        storage.delete_job_description_html(key)
    jobs_deleted = db.execute(
        delete(Job).where(*purge_condition).execution_options(synchronize_session=False)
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
    db: Session, *, name: str, provider: str, configuration: dict[str, Any], is_enabled: bool = True,
    crawl_interval_minutes: Optional[int] = None,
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
        crawl_interval_minutes=crawl_interval_minutes,
    )
    db.add(source)
    db.commit()
    db.refresh(source)
    return source


def delete_source(db: Session, source: JobSource) -> None:
    """Delete a source and every job it owns (DB cascades the rest).

    R2 description objects are cleaned up first - a cascade delete at the DB
    level would otherwise leave them orphaned in object storage forever.
    """
    r2_keys = list(db.scalars(
        select(Job.description_html_r2_key)
        .where(Job.source_id == source.id, Job.description_html_r2_key.is_not(None))
    ))
    for key in r2_keys:
        storage.delete_job_description_html(key)
    db.delete(source)
    db.commit()


def delete_job(db: Session, job: Job) -> None:
    """Delete a single job (its R2 description object, if any, first)."""
    storage.delete_job_description_html(job.description_html_r2_key)
    db.delete(job)
    db.commit()


def set_jobs_hidden_for_source(db: Session, source_id: uuid.UUID, hidden: bool) -> int:
    """Bulk hide/unhide every job belonging to one source. Returns rows affected."""
    result = db.execute(
        update(Job).where(Job.source_id == source_id).values(is_hidden=hidden)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return result.rowcount or 0


def enabled_sources(db: Session) -> Iterable[JobSource]:
    return list(db.scalars(select(JobSource).where(JobSource.is_enabled.is_(True)).order_by(JobSource.name)))


# --- Per-source scheduling --------------------------------------------------
# A source's own `crawl_interval_minutes` overrides the scheduler's global
# default; `next_run_at` is the single source of truth for when it is due,
# advanced after every run (scheduled or manually triggered) so a manual
# "scrape now" doesn't get immediately re-run by the next scheduler tick.

def crawl_interval_for_source(source: JobSource, default_minutes: int) -> timedelta:
    minutes = source.crawl_interval_minutes or default_minutes
    return timedelta(minutes=max(5, minutes))


def advance_schedule(
    db: Session, source: JobSource, default_interval_minutes: int, now: Optional[datetime] = None
) -> None:
    now = now or utcnow()
    source.next_run_at = now + crawl_interval_for_source(source, default_interval_minutes)
    db.commit()


def due_sources(
    db: Session, *, default_interval_minutes: int, now: Optional[datetime] = None
) -> list[JobSource]:
    """Enabled sources whose next_run_at has arrived (or never run), overdue first."""
    now = now or utcnow()
    stmt = (
        select(JobSource)
        .where(
            JobSource.is_enabled.is_(True),
            or_(JobSource.next_run_at.is_(None), JobSource.next_run_at <= now),
            # Circuit breaker: blocked sources wait for an admin; cooling-down
            # sources wait out their cooldown. Neither holds up the others.
            JobSource.source_status != STATUS_BLOCKED,
            or_(JobSource.cooldown_until.is_(None), JobSource.cooldown_until <= now),
        )
        .order_by(JobSource.next_run_at.is_not(None), JobSource.next_run_at, JobSource.name)
    )
    return list(db.scalars(stmt))
