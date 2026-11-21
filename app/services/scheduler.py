"""In-process scheduler for periodic job-source ingestion.

Runs a lightweight tick (every ``JOB_SCHEDULER_TICK_SECONDS``) inside the
FastAPI process. The global ``scheduler_settings`` row is a master on/off
switch plus the *default* interval; each source can override its own
interval (``JobSource.crawl_interval_minutes``), and ``JobSource.next_run_at``
is the actual per-source due time, advanced after every run - scheduled or
manually triggered from the admin panel - via
``ingestion_service.advance_schedule``. Editing the admin panel changes
behaviour immediately, no restart needed.

Single collector: several API processes or deployments may share one
database, but only the one holding the lease on the settings row
(``lease_owner`` / ``lease_until``) runs scheduled scrapes and cleanup. The
holder renews it every minute; if it stops, another takes over once the
lease expires (``LEASE_SECONDS``).

Caveat:
* A tick that runs long (e.g. the RezJd aggregator's pagination) blocks the
  next tick, not the API itself (APScheduler runs it in a worker thread).
"""
from __future__ import annotations

import logging
import os
import socket
import threading
import uuid
from datetime import timedelta

from sqlalchemy import or_, update

from app import config
from app.db.job_models import SCHEDULER_SETTING_ID, SchedulerSetting
from app.db.session import session_scope
from app.services.jobs.ingestion_service import (
    advance_schedule,
    delete_jobs_older_than,
    due_sources,
    purge_old_records,
    run_ingestion,
    source_is_runnable,
    utcnow,
)

logger = logging.getLogger(__name__)

_scheduler = None

# Identifies this server process as the lease holder.
INSTANCE_ID = f"{socket.gethostname()[:120]}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
LEASE_SECONDS = max(180, 3 * config.JOB_SCHEDULER_TICK_SECONDS)
_lease_notice_logged = False


def claim_lease(db, now=None) -> bool:
    """Take or renew the collector lease. True if this process holds it."""
    global _lease_notice_logged
    now = now or utcnow()
    get_or_create_settings(db)
    result = db.execute(
        update(SchedulerSetting)
        .where(
            SchedulerSetting.id == SCHEDULER_SETTING_ID,
            or_(
                SchedulerSetting.lease_owner.is_(None),
                SchedulerSetting.lease_owner == INSTANCE_ID,
                SchedulerSetting.lease_until.is_(None),
                SchedulerSetting.lease_until < now,
            ),
        )
        .values(lease_owner=INSTANCE_ID, lease_until=now + timedelta(seconds=LEASE_SECONDS))
        .execution_options(synchronize_session=False)
    )
    db.commit()
    held = (result.rowcount or 0) == 1
    if not held and not _lease_notice_logged:
        owner = db.get(SchedulerSetting, SCHEDULER_SETTING_ID)
        db.refresh(owner)
        logger.warning(
            "Job scheduler idle: another server (%s) is collecting jobs for this database.", owner.lease_owner
        )
        _lease_notice_logged = True
    elif held:
        _lease_notice_logged = False
    return held


def release_lease(db) -> None:
    db.execute(
        update(SchedulerSetting)
        .where(SchedulerSetting.id == SCHEDULER_SETTING_ID, SchedulerSetting.lease_owner == INSTANCE_ID)
        .values(lease_owner=None, lease_until=None)
        .execution_options(synchronize_session=False)
    )
    db.commit()


def _renew_lease() -> None:
    """Heartbeat: keep the lease while a long scrape is still running."""
    try:
        with session_scope() as db:
            settings = get_or_create_settings(db)
            if settings.enabled:
                claim_lease(db)
    except Exception:  # noqa: BLE001 - never crash the scheduler loop
        logger.exception("Scheduler lease renewal failed")


def get_or_create_settings(db) -> SchedulerSetting:
    settings = db.get(SchedulerSetting, SCHEDULER_SETTING_ID)
    if settings is None:
        settings = SchedulerSetting(id=SCHEDULER_SETTING_ID, enabled=False, interval_minutes=360)
        db.add(settings)
        db.commit()
        db.refresh(settings)
    return settings


def run_sources(db, sources, *, trigger: str, default_interval_minutes: int, now=None) -> dict:
    """Ingest each given source once, advancing its schedule; never raises."""
    now = now or utcnow()
    summary = {"sources_run": 0, "sources_failed": 0, "sources_skipped": 0, "created": 0, "updated": 0}
    for source in sources:
        runnable, _reason = source_is_runnable(source, now)
        if not runnable or source.source_status == "blocked":
            # Blocked / cooling down: never re-request a site that said no.
            summary["sources_skipped"] += 1
            continue
        try:
            run = run_ingestion(db, source, trigger=trigger)
        except Exception as exc:  # noqa: BLE001 - one source's failure must not stop the others
            summary["sources_failed"] += 1
            logger.warning("Ingestion failed for source %s: %s", source.id, exc)
        else:
            summary["sources_run"] += 1
            if run.status == "failed":
                summary["sources_failed"] += 1
            summary["created"] += run.records_created
            summary["updated"] += run.records_updated
        advance_schedule(db, source, default_interval_minutes, now)
    return summary


def run_all_enabled_sources(db, *, trigger: str = "admin") -> dict:
    """Ingest every enabled source once regardless of its schedule (the admin "run all now" button)."""
    from app.services.jobs.ingestion_service import enabled_sources

    settings = get_or_create_settings(db)
    return run_sources(
        db, enabled_sources(db), trigger=trigger, default_interval_minutes=settings.interval_minutes
    )


def _tick() -> None:
    try:
        with session_scope() as db:
            settings = get_or_create_settings(db)
            if not settings.enabled:
                return
            now = utcnow()
            if not claim_lease(db, now):
                return
            due = due_sources(db, default_interval_minutes=settings.interval_minutes, now=now)
            if not due:
                return
            summary = run_sources(
                db, due, trigger="schedule", default_interval_minutes=settings.interval_minutes, now=now
            )
            try:
                purge_old_records(db, now=now)
            except Exception:
                logger.exception("Scheduled purge_old_records failed")
            settings = db.get(SchedulerSetting, SCHEDULER_SETTING_ID)
            settings.last_run_at = now
            settings.last_run_status = "failed" if summary["sources_failed"] else "succeeded"
            settings.last_run_summary = (
                f"{summary['sources_run']} source(s) run, {summary['sources_failed']} failed, "
                f"{summary['created']} created, {summary['updated']} updated."
            )[:2000]
            db.commit()
    except Exception:  # noqa: BLE001 - a tick must never crash the scheduler loop
        logger.exception("Scheduler tick failed")


_cleanup_lock = threading.Lock()


def run_job_cleanup(db, *, days: int, trigger: str) -> int | None:
    """Delete jobs older than ``days`` (unless saved) and record the result on
    the settings row. Returns the count, or None if a cleanup is already running."""
    if not _cleanup_lock.acquire(blocking=False):
        return None
    try:
        now = utcnow()
        try:
            deleted = delete_jobs_older_than(db, days, now)
            summary = f"{trigger}: deleted {deleted} job(s) older than {days} day(s)."
        except Exception:
            db.rollback()
            logger.exception("Job cleanup failed")
            deleted, summary = 0, f"{trigger}: failed - see server log."
        settings = get_or_create_settings(db)
        settings.cleanup_last_run_at = now
        settings.cleanup_last_summary = summary[:500]
        db.commit()
        return deleted
    finally:
        _cleanup_lock.release()


def _sweep_old_jobs() -> None:
    """Automatic cleanup: runs on its own timer (independent of scraping) and
    only deletes anything when an admin has turned auto-cleanup on."""
    try:
        with session_scope() as db:
            settings = get_or_create_settings(db)
            if settings.cleanup_enabled and claim_lease(db):
                run_job_cleanup(db, days=settings.cleanup_max_age_days, trigger="Automatic")
    except Exception:  # noqa: BLE001 - never crash the scheduler loop
        logger.exception("Old-job sweep failed")


def start() -> None:
    """Start the background tick loop. Safe to call multiple times (no-op if already running)."""
    global _scheduler
    if not config.JOB_SCHEDULER_ENABLED or _scheduler is not None:
        return
    from apscheduler.schedulers.background import BackgroundScheduler

    _scheduler = BackgroundScheduler(daemon=True)
    _scheduler.add_job(
        _tick, "interval", seconds=config.JOB_SCHEDULER_TICK_SECONDS,
        id="job_ingestion_tick", max_instances=1, coalesce=True,
    )
    _scheduler.add_job(
        _renew_lease, "interval", seconds=60, id="collector_lease", max_instances=1, coalesce=True,
    )
    _scheduler.add_job(
        _sweep_old_jobs, "interval", minutes=config.JOB_MAX_AGE_SWEEP_MINUTES,
        id="old_job_sweep", max_instances=1, coalesce=True,
    )
    _scheduler.start()
    logger.info(
        "Job scheduler started (tick every %ss, instance %s, R2 bucket %s)",
        config.JOB_SCHEDULER_TICK_SECONDS, INSTANCE_ID, config.R2_BUCKET or "disabled",
    )


def stop() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None
        try:  # hand the lease over immediately instead of waiting for it to expire
            with session_scope() as db:
                release_lease(db)
        except Exception:  # noqa: BLE001
            logger.warning("Could not release the scheduler lease", exc_info=True)
