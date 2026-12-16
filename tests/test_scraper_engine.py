"""The scraper engine: a separate process fed by a queue in the database."""
from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import select

from app.db.job_models import Job, JobIngestionRun
from app.services import scheduler
from app.services.jobs import run_control
from app.services.jobs.greenhouse_connector import GreenhouseConnector
from app.services.jobs.ingestion_service import claim_queued_run, create_source, start_run, utcnow
from tests.jobs_helpers import gh_job

API = "/api/v1/admin"


@pytest.fixture(autouse=True)
def _fresh_engine(monkeypatch):
    monkeypatch.setattr(scheduler, "_holding_lease", False)


def _source(db, name="Acme", **kw):
    return create_source(db, name=name, provider="greenhouse", configuration={"board_token": name.lower()}, **kw)


def _runs(db):
    db.expire_all()
    return list(db.scalars(select(JobIngestionRun).order_by(JobIngestionRun.started_at)))


def test_api_process_never_starts_the_scraper(client, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app

    monkeypatch.setattr(scheduler, "start", lambda: pytest.fail("the API must not scrape"))
    with TestClient(app) as started:
        assert started.get("/healthz").status_code == 200
    assert scheduler._scheduler is None


def test_run_all_is_queued_by_the_api_and_done_by_the_engine(client, auth_as, db_session, monkeypatch):
    monkeypatch.setattr("app.config.JOB_INGESTION_ENABLED", True)
    good = _source(db_session)
    _source(db_session, "Off", is_enabled=False)
    blocked = _source(db_session, "Blocked")
    blocked.source_status = "blocked"
    db_session.commit()
    fetched = []
    monkeypatch.setattr(GreenhouseConnector, "fetch_jobs",
                        lambda self, cfg, client=None: fetched.append(cfg["board_token"]) or [gh_job(1)])
    auth_as("admin-1", "admin@example.com", admin=True)

    off = client.post(f"{API}/scheduler/run-now")
    assert off.status_code == 409 and "turned off" in off.json()["detail"]
    assert client.patch(f"{API}/scheduler", json={"enabled": True}).json()["engine_online"] is False
    assert "not running" in client.post(f"{API}/scheduler/run-now").json()["detail"]
    scheduler._heartbeat()
    assert client.post(f"{API}/scheduler/run-now").json()["queued"] == 1
    assert client.post(f"{API}/scheduler/run-now").json()["queued"] == 0  # already waiting
    assert fetched == []  # the API itself fetched nothing

    scheduler._process_queue()
    assert fetched == ["acme"]
    run, = _runs(db_session)
    assert (run.status, run.trigger, run.records_created) == ("succeeded", "admin", 1)
    assert db_session.scalar(select(Job.title)) is not None
    assert good.next_run_at is not None


def test_turning_the_engine_off_stops_everything_until_it_is_turned_on(client, auth_as, db_session, monkeypatch):
    first, second, third = (_source(db_session, name) for name in ("One", "Two", "Three"))
    auth_as("admin-1", "admin@example.com", admin=True)
    switch = lambda on: client.patch(f"{API}/scheduler", json={"enabled": on}).json()  # noqa: E731
    switch(True)
    scheduler._heartbeat()
    fetched = []

    def fetch(self, cfg, client=None):
        fetched.append(cfg["board_token"])
        if len(fetched) == 1:  # turned off while the first of three is being scraped
            assert switch(False)["enabled"] is False
        return [gh_job(1)]

    monkeypatch.setattr(GreenhouseConnector, "fetch_jobs", fetch)
    for source in (first, second, third):
        source.next_run_at = utcnow() - timedelta(minutes=5)
    db_session.commit()
    scheduler._tick()
    assert len(fetched) == 1
    scheduler._tick()
    assert len(fetched) == 1
    assert switch(True)["engine_online"] is True
    scheduler._tick()
    assert len(fetched) == 3 and len(set(fetched)) == 3

    running = start_run(db_session, first, "admin")
    waiting = start_run(db_session, second, "admin", queued=True)
    switch(False)
    db_session.expire_all()
    assert run_control.control_state(running) == "stopping"
    assert waiting.status == "failed" and claim_queued_run(db_session) is None


def test_settings_row_created_by_two_requests_at_once(db_session, monkeypatch):
    scheduler.get_or_create_settings(db_session)
    db_session.expunge_all()
    real, answers = db_session.get, [None]  # the first look finds nothing yet
    monkeypatch.setattr(db_session, "get", lambda *a, **k: answers.pop() if answers else real(*a, **k))
    assert scheduler.get_or_create_settings(db_session).interval_minutes == 360


def test_queued_run_can_be_cancelled_but_not_paused(db_session):
    run = start_run(db_session, _source(db_session), "admin", queued=True)
    with pytest.raises(run_control.RunNotRunning):
        run_control.request_control(db_session, run.id, "pause")
    assert run_control.control_state(run) == "queued"  # still in the queue
    cancelled = run_control.request_control(db_session, run.id, "stop")
    assert (cancelled.status, cancelled.failure_class) == ("failed", run_control.STOPPED_BY_ADMIN)
    assert claim_queued_run(db_session) is None


def test_taking_over_fails_interrupted_runs_but_keeps_queued_ones(db_session):
    start_run(db_session, _source(db_session, "Interrupted"), "schedule")
    start_run(db_session, _source(db_session, "Waiting"), "admin", queued=True)
    scheduler._heartbeat()
    interrupted, waiting = _runs(db_session)
    assert interrupted.status == "failed"
    assert run_control.control_state(waiting) == "queued"

    # Later heartbeats must not touch the engine's own running scrapes.
    mine = claim_queued_run(db_session)
    scheduler._heartbeat()
    db_session.refresh(mine)
    assert mine.status == "running"


def test_second_engine_stays_idle(db_session, monkeypatch):
    monkeypatch.setattr(scheduler, "INSTANCE_ID", "server:1:a")
    scheduler._heartbeat()
    start_run(db_session, _source(db_session), "admin", queued=True)
    monkeypatch.setattr(scheduler, "INSTANCE_ID", "laptop:2:b")
    monkeypatch.setattr(GreenhouseConnector, "fetch_jobs", lambda *a, **k: pytest.fail("must stay idle"))
    scheduler._process_queue()
    assert run_control.control_state(_runs(db_session)[0]) == "queued"


def test_forgotten_queued_run_is_not_started_hours_later(db_session):
    run = start_run(db_session, _source(db_session), "admin", queued=True)
    run.started_at = utcnow() - timedelta(hours=3)
    db_session.commit()
    assert claim_queued_run(db_session) is None
    assert _runs(db_session)[0].status == "failed"


def test_engine_deletes_expired_ai_answers(sql_engine, db_session):
    from app.db.ai_models import AICacheEntry

    for key, hours in (("old", -1), ("fresh", 1)):
        db_session.add(AICacheEntry(
            cache_key=key, scope_uid="u", task_type="analysis", payload="{}",
            expires_at=utcnow() + timedelta(hours=hours),
        ))
    db_session.commit()
    scheduler._purge_ai_cache()
    assert list(db_session.scalars(select(AICacheEntry.cache_key))) == ["fresh"]
