"""Job-scraping loop of the scraper engine (``python -m app.scraper_engine``).

The API process never runs this; it only queues runs and edits settings in
the database. The engine picks up queued runs every few seconds and runs a
scheduling tick every ``JOB_SCHEDULER_TICK_SECONDS``.

The global ``scheduler_settings`` row is a master on/off
switch plus the *default* interval; each source can override its own
interval (``JobSource.crawl_interval_minutes``), and ``JobSource.next_run_at``
is the actual per-source due time, advanced after every run - scheduled or
manually triggered from the admin panel - via
``ingestion_service.advance_schedule``. Editing the admin panel changes
behaviour immediately, no restart needed.

Single collector: several engines may share one database, but only the one
holding the lease on the settings row (``lease_owner`` / ``lease_until``)
does any work. The holder renews it every minute; if it stops, another takes
over once the lease expires (``LEASE_SECONDS``).

Queued ("Scrape now") and scheduled runs have one worker thread each, so a
long or paused scheduled scrape does not hold up a manual one.
"""
from __future__ import annotations

import logging
import os
import socket
import threading
import uuid
from contextlib import contextmanager
from datetime import timedelta, timezone

from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError

from app import config
from app.ai.engine import purge_expired_cache
from app.db.job_models import SCHEDULER_SETTING_ID, JobSource, SchedulerSetting
from app.db.session import session_scope
from app.services.jobs.ingestion_service import (
    advance_schedule,
    claim_queued_run,
    delete_jobs_older_than,
    due_sources,
    has_queued_run,
    mark_orphaned_runs_failed,
    purge_old_records,
    run_ingestion,
    source_is_runnable,
    utcnow,
)

logger = logging.getLogger(__name__)

_scheduler = None

# Identifies this process as the lease holder.
INSTANCE_ID = f"{socket.gethostname()[:120]}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
LEASE_SECONDS = max(180, 3 * config.JOB_SCHEDULER_TICK_SECONDS)
_lease_notice_logged = False
QUEUE_POLL_SECONDS = 5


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
            "Scraper engine idle: another one (%s) is collecting jobs for this database.", owner.lease_owner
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


_state_lock = threading.RLock()
_holding_lease = False
_active_scrapes = 0


def engine_online(settings: SchedulerSetting, now=None) -> bool:
    """Whether some scraper engine is alive, judged by its lease."""
    until = settings.lease_until
    if not settings.lease_owner or until is None:
        return False
    if until.tzinfo is None:
        until = until.replace(tzinfo=timezone.utc)
    return until > (now or utcnow())


def _ensure_lease(db, now=None) -> bool:
    """Hold the lease, tidying up after the previous engine on taking it over."""
    global _holding_lease
    with _state_lock:
        held = claim_lease(db, now)
        if held and not _holding_lease and _active_scrapes == 0:
            orphaned = mark_orphaned_runs_failed(db)
            if orphaned:
                logger.warning("Marked %d interrupted ingestion run(s) as failed", orphaned)
        _holding_lease = held
        return held


@contextmanager
def _scraping():
    global _active_scrapes
    with _state_lock:
        _active_scrapes += 1
    try:
        yield
    finally:
        with _state_lock:
            _active_scrapes -= 1


def _heartbeat() -> None:
    """Keep the lease, also while a long scrape is running."""
    try:
        with session_scope() as db:
            _ensure_lease(db)
    except Exception:  # noqa: BLE001 - never crash the scheduler loop
        logger.exception("Scraper lease renewal failed")


def _process_queue() -> None:
    """Run everything admins asked for with "Scrape now", oldest first."""
    try:
        with session_scope() as db:
            # The check is a plain read: this polls often, and is mostly idle.
            while has_queued_run(db) and _ensure_lease(db):
                with _scraping():
                    run = claim_queued_run(db)
                    if run is None:
                        return
                    source = db.get(JobSource, run.source_id)
                    run_ingestion(db, source, trigger="admin", run=run)
                    # A manual run still advances the per-source schedule, so
                    # the next automatic tick does not immediately repeat it.
                    advance_schedule(db, source, get_or_create_settings(db).interval_minutes)
    except Exception:  # noqa: BLE001 - never crash the scheduler loop
        logger.exception("Queued ingestion failed")


def switched_on(db) -> bool:
    """The admin panel's on/off switch, read fresh: it may change mid-round."""
    return bool(db.scalar(select(SchedulerSetting.enabled).where(SchedulerSetting.id == SCHEDULER_SETTING_ID)))


def get_or_create_settings(db) -> SchedulerSetting:
    settings = db.get(SchedulerSetting, SCHEDULER_SETTING_ID)
    if settings is None:
        settings = SchedulerSetting(id=SCHEDULER_SETTING_ID, enabled=False, interval_minutes=360)
        db.add(settings)
        try:
            db.commit()
        except IntegrityError:  # another request created it at the same moment
            db.rollback()
            return db.get(SchedulerSetting, SCHEDULER_SETTING_ID)
        db.refresh(settings)
    return settings


def run_sources(db, sources, *, trigger: str, default_interval_minutes: int, now=None, keep_going=None) -> dict:
    """Ingest each given source once, advancing its schedule; never raises.

    ``keep_going`` is asked before each source, so a long round can be ended."""
    now = now or utcnow()
    summary = {"sources_run": 0, "sources_failed": 0, "sources_skipped": 0, "created": 0, "updated": 0}
    for source in sources:
        if keep_going is not None and not keep_going():
            break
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


def _tick() -> None:
    try:
        with session_scope() as db:
            settings = get_or_create_settings(db)
            if not settings.enabled:
                return
            now = utcnow()
            if not _ensure_lease(db, now):
                return
            due = due_sources(db, default_interval_minutes=settings.interval_minutes, now=now)
            if not due:
                return
            with _scraping():
                summary = run_sources(
                    db, due, trigger="schedule", default_interval_minutes=settings.interval_minutes, now=now,
                    keep_going=lambda: switched_on(db),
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
            if settings.cleanup_enabled and _ensure_lease(db):
                run_job_cleanup(db, days=settings.cleanup_max_age_days, trigger="Automatic")
    except Exception:  # noqa: BLE001 - never crash the scheduler loop
        logger.exception("Old-job sweep failed")


def _purge_ai_cache() -> None:
    """Delete expired AI answers; they are built from people's resumes."""
    try:
        with session_scope() as db:
            removed = purge_expired_cache(db)
        if removed:
            logger.info("Removed %d expired AI cache entries", removed)
    except Exception:  # noqa: BLE001 - never crash the scheduler loop
        logger.exception("AI cache cleanup failed")


def start() -> None:
    """Start the engine's background jobs (no-op if already running)."""
    global _scheduler
    if _scheduler is not None:
        return
    from apscheduler.schedulers.background import BackgroundScheduler

    _heartbeat()  # take the lease now, so the admin panel sees the engine at once
    _scheduler = BackgroundScheduler(daemon=True)
    for job, trigger in (
        (_tick, {"seconds": config.JOB_SCHEDULER_TICK_SECONDS}),
        (_process_queue, {"seconds": QUEUE_POLL_SECONDS}),
        (_heartbeat, {"seconds": 60}),
        (_sweep_old_jobs, {"minutes": config.JOB_MAX_AGE_SWEEP_MINUTES}),
        (_purge_ai_cache, {"hours": 1}),
    ):
        _scheduler.add_job(job, "interval", max_instances=1, coalesce=True, **trigger)
    _scheduler.start()
    logger.info(
        "Scraper engine started (tick every %ss, instance %s, R2 bucket %s)",
        config.JOB_SCHEDULER_TICK_SECONDS, INSTANCE_ID, config.R2_BUCKET or "disabled",
    )


def stop() -> None:
    """Stop working and hand the lease over at once. Scrapes in progress are cut
    off by the process exiting; the jobs they already saved are kept."""
    global _scheduler, _holding_lease
    if _scheduler is None:
        return
    _scheduler.shutdown(wait=False)
    _scheduler = None
    try:
        with session_scope() as db:
            if _holding_lease:
                mark_orphaned_runs_failed(db)
            release_lease(db)
    except Exception:  # noqa: BLE001
        logger.warning("Could not release the scraper lease", exc_info=True)
    _holding_lease = False
