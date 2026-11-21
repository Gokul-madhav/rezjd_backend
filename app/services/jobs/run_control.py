"""Admin pause / resume / stop for an ingestion run that is in progress.

The request is stored on the running ``job_ingestion_runs`` row itself (in
``failure_class``, which is otherwise unused until the run finishes), so it
reaches the worker thread even when the admin's click is served by a
different server process than the one doing the scrape - and it needs no
schema change. The worker polls it at safe points (before each page and
each job-description request) through a :class:`RunCheckpoint`.

Stopping is cooperative: whatever was already saved stays saved, and the
run finishes as soon as the current request returns.
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Callable, Optional

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.db.job_models import JobIngestionRun
from app.db.session import session_scope

logger = logging.getLogger(__name__)

PAUSE_REQUESTED = "PAUSE_REQUESTED"
STOP_REQUESTED = "STOP_REQUESTED"
#: failure_class of a run that finished because an admin stopped it.
STOPPED_BY_ADMIN = "STOPPED_BY_ADMIN"
CONTROL_FLAGS = frozenset({PAUSE_REQUESTED, STOP_REQUESTED})

_POLL_SECONDS = 2.0


class RunStopped(Exception):
    """Raised inside a run when an admin asked it to stop."""


class RunNotRunning(ValueError):
    pass


def control_state(run: JobIngestionRun) -> Optional[str]:
    """"paused" / "stopping" for a running run with a pending request, else None."""
    if run.status != "running":
        return None
    return {PAUSE_REQUESTED: "paused", STOP_REQUESTED: "stopping"}.get(run.failure_class or "")


def request_control(db: Session, run_id: uuid.UUID, action: str) -> JobIngestionRun:
    """Apply an admin action ("pause", "resume" or "stop") to a running run."""
    flag = {"pause": PAUSE_REQUESTED, "resume": None, "stop": STOP_REQUESTED}[action]
    query = update(JobIngestionRun).where(
        JobIngestionRun.id == run_id, JobIngestionRun.status == "running"
    )
    if action != "stop":
        # Once a stop was requested it can't be turned back into a pause/resume.
        query = query.where(
            (JobIngestionRun.failure_class.is_(None)) | (JobIngestionRun.failure_class != STOP_REQUESTED)
        )
    changed = db.execute(
        query.values(failure_class=flag).execution_options(synchronize_session=False)
    ).rowcount
    db.commit()
    run = db.get(JobIngestionRun, run_id)
    if run is not None:
        db.refresh(run)
    if run is None:
        raise LookupError("Run not found.")
    if not changed:
        if run.status != "running":
            raise RunNotRunning("This run has already finished.")
        raise RunNotRunning("This run is already stopping.")
    return run


def _read_flag(run_id: uuid.UUID) -> Optional[str]:
    try:
        with session_scope() as s:
            return s.scalar(select(JobIngestionRun.failure_class).where(JobIngestionRun.id == run_id))
    except Exception:
        # A transient DB hiccup must not kill the scrape; just try again later.
        logger.exception("Could not read control flag for run %s", run_id)
        return None


class RunCheckpoint:
    """Callable the scraper invokes at safe points.

    Returns immediately while the run should keep going, blocks while it is
    paused, and raises :class:`RunStopped` once a stop was requested.
    ``on_pause_change(True/False)`` lets the caller update the live log.
    """

    def __init__(self, run_id: uuid.UUID,
                 on_pause_change: Optional[Callable[[bool], None]] = None) -> None:
        self.run_id = run_id
        self.on_pause_change = on_pause_change
        self._last_check = 0.0
        self._last_flag: Optional[str] = None

    def _flag(self, force: bool = False) -> Optional[str]:
        now = time.monotonic()
        if force or now - self._last_check >= _POLL_SECONDS:
            self._last_check = now
            self._last_flag = _read_flag(self.run_id)
        return self._last_flag

    def __call__(self) -> None:
        flag = self._flag()
        if flag == STOP_REQUESTED:
            raise RunStopped()
        if flag != PAUSE_REQUESTED:
            return
        logger.info("Run %s paused by an admin", self.run_id)
        if self.on_pause_change:
            self.on_pause_change(True)
        while flag == PAUSE_REQUESTED:
            time.sleep(_POLL_SECONDS)
            flag = self._flag(force=True)
        if flag == STOP_REQUESTED:
            raise RunStopped()
        logger.info("Run %s resumed by an admin", self.run_id)
        if self.on_pause_change:
            self.on_pause_change(False)
