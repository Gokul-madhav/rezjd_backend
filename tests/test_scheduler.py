"""Scheduler settings API, per-source scheduling, and admin jobs management."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.db.job_models import SCHEDULER_SETTING_ID, Job, SchedulerSetting
from app.services import scheduler
from app.services.jobs.ingestion_service import (
    advance_schedule,
    create_source,
    delete_job,
    delete_source,
    due_sources,
    set_jobs_hidden_for_source,
)
from tests.jobs_helpers import gh_handler, gh_job, mock_client

NOW = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc)


def _aware(value):
    return value.replace(tzinfo=timezone.utc) if value and value.tzinfo is None else value


def _gh_source(db, **kw):
    return create_source(db, name=kw.pop("name", "Acme"), provider="greenhouse",
                         configuration={"board_token": "acme"}, **kw)


# ---------------------------------------------------------------------------
# Scheduler settings API
# ---------------------------------------------------------------------------

def test_scheduler_endpoints_require_admin(client, auth_as, sql_engine):
    auth_as("plain", "plain@example.com")
    assert client.get("/api/v1/admin/scheduler").status_code == 403
    assert client.patch("/api/v1/admin/scheduler", json={"enabled": True}).status_code == 403


def test_get_scheduler_creates_default_row(client, auth_as, sql_engine):
    auth_as("admin-1", "admin@example.com", admin=True)
    resp = client.get("/api/v1/admin/scheduler")
    assert resp.status_code == 200
    data = resp.json()
    assert data["enabled"] is False
    assert data["interval_minutes"] == 360
    assert data["last_run_at"] is None


def test_update_scheduler_settings(client, auth_as, sql_engine):
    auth_as("admin-1", "admin@example.com", admin=True)
    resp = client.patch("/api/v1/admin/scheduler", json={"enabled": True, "interval_minutes": 120})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["enabled"] is True
    assert data["interval_minutes"] == 120

    rejected = client.patch("/api/v1/admin/scheduler", json={"interval_minutes": 1})
    assert rejected.status_code == 422


# ---------------------------------------------------------------------------
# Per-source scheduling
# ---------------------------------------------------------------------------

def test_add_source_seeds_next_run_at_so_it_does_not_fire_with_everything_else(client, auth_as, sql_engine):
    """A freshly created scenario must not read as "due now" - that's what
    made every new scenario pile into the very next scheduler tick alongside
    whatever else happened to be due, instead of waiting out its own
    schedule like the admin configured."""
    auth_as("admin-1", "admin@example.com", admin=True)
    client.patch("/api/v1/admin/scheduler", json={"interval_minutes": 120})

    created = client.post("/api/v1/admin/job-sources", json={
        "name": "Fresh scenario", "provider": "greenhouse",
        "configuration": {"board_token": "acme"},
    })
    assert created.status_code == 201
    data = created.json()
    assert data["next_run_at"] is not None  # not left null ("due now")

    with_override = client.post("/api/v1/admin/job-sources", json={
        "name": "Fresh scenario with its own schedule", "provider": "greenhouse",
        "configuration": {"board_token": "acme2"}, "crawl_interval_minutes": 15,
    })
    assert with_override.status_code == 201
    data2 = with_override.json()
    t1 = datetime.fromisoformat(data["next_run_at"])
    t2 = datetime.fromisoformat(data2["next_run_at"])
    assert t2 < t1  # its own 15-minute schedule, not the 120-minute default


def test_update_source_interval_reseeds_next_run_at_immediately(client, auth_as, sql_engine):
    """Changing a scenario's own schedule takes effect right away - it should
    not have to wait for the old (default-interval) next_run_at to lapse."""
    auth_as("admin-1", "admin@example.com", admin=True)
    created = client.post("/api/v1/admin/job-sources", json={
        "name": "Acme", "provider": "greenhouse", "configuration": {"board_token": "acme"},
    }).json()
    original_next_run = datetime.fromisoformat(created["next_run_at"])

    updated = client.patch(f"/api/v1/admin/job-sources/{created['id']}",
                            json={"crawl_interval_minutes": 10}).json()
    assert datetime.fromisoformat(updated["next_run_at"]) < original_next_run

    # Re-sending the same interval must not needlessly reschedule again.
    unchanged = client.patch(f"/api/v1/admin/job-sources/{created['id']}",
                              json={"crawl_interval_minutes": 10}).json()
    assert _aware(datetime.fromisoformat(unchanged["next_run_at"].replace("Z", ""))) == \
        _aware(datetime.fromisoformat(updated["next_run_at"].replace("Z", "")))


def test_due_sources_includes_never_run_and_overdue_excludes_future(db_session):
    never_run = _gh_source(db_session, name="Never run")
    overdue = _gh_source(db_session, name="Overdue")
    overdue.next_run_at = NOW - timedelta(minutes=5)
    not_due = _gh_source(db_session, name="Not due")
    not_due.next_run_at = NOW + timedelta(hours=1)
    disabled_but_due = _gh_source(db_session, name="Disabled", is_enabled=False)
    disabled_but_due.next_run_at = NOW - timedelta(minutes=5)
    db_session.commit()

    due = due_sources(db_session, default_interval_minutes=360, now=NOW)
    due_ids = {s.id for s in due}
    assert never_run.id in due_ids
    assert overdue.id in due_ids
    assert not_due.id not in due_ids
    assert disabled_but_due.id not in due_ids


def test_advance_schedule_uses_source_override_or_global_default(db_session):
    default_source = _gh_source(db_session, name="Default interval")
    override_source = _gh_source(db_session, name="Custom interval", crawl_interval_minutes=30)
    db_session.commit()

    advance_schedule(db_session, default_source, default_interval_minutes=360, now=NOW)
    advance_schedule(db_session, override_source, default_interval_minutes=360, now=NOW)

    assert _aware(default_source.next_run_at) == NOW + timedelta(minutes=360)
    assert _aware(override_source.next_run_at) == NOW + timedelta(minutes=30)


def test_tick_skips_sources_not_yet_due(db_session, sql_engine, monkeypatch):
    source = _gh_source(db_session)
    source.next_run_at = NOW + timedelta(hours=1)
    db_session.commit()

    settings = scheduler.get_or_create_settings(db_session)
    settings.enabled = True
    db_session.commit()

    monkeypatch.setattr(scheduler, "utcnow", lambda: NOW)
    scheduler._tick()

    refreshed_settings = db_session.get(SchedulerSetting, SCHEDULER_SETTING_ID)
    assert refreshed_settings.last_run_at is None  # nothing was due - tick was a no-op
    db_session.refresh(source)
    assert _aware(source.next_run_at) == NOW + timedelta(hours=1)  # untouched


def test_tick_runs_due_source_and_advances_its_schedule(db_session, sql_engine, monkeypatch):
    import app.services.jobs.greenhouse_connector as gh_module

    source = _gh_source(db_session)  # next_run_at is None -> due immediately
    settings = scheduler.get_or_create_settings(db_session)
    settings.enabled = True
    settings.interval_minutes = 180
    db_session.commit()

    monkeypatch.setattr(
        gh_module.GreenhouseConnector, "fetch_jobs", lambda self, cfg, client=None: [gh_job(1)]
    )
    monkeypatch.setattr(scheduler, "utcnow", lambda: NOW)
    scheduler._tick()

    db_session.refresh(source)
    assert _aware(source.next_run_at) == NOW + timedelta(minutes=180)  # global default, no override
    assert db_session.scalar(select(Job).where(Job.external_id == "1")) is not None

    db_session.expire_all()  # _tick() committed via its own session_scope() session
    refreshed_settings = db_session.get(SchedulerSetting, SCHEDULER_SETTING_ID)
    assert _aware(refreshed_settings.last_run_at) == NOW
    assert refreshed_settings.last_run_status == "succeeded"


def test_tick_respects_per_source_interval_override(db_session, sql_engine, monkeypatch):
    import app.services.jobs.greenhouse_connector as gh_module

    source = _gh_source(db_session, crawl_interval_minutes=15)
    settings = scheduler.get_or_create_settings(db_session)
    settings.enabled = True
    settings.interval_minutes = 360
    db_session.commit()

    monkeypatch.setattr(
        gh_module.GreenhouseConnector, "fetch_jobs", lambda self, cfg, client=None: [gh_job(1)]
    )
    monkeypatch.setattr(scheduler, "utcnow", lambda: NOW)
    scheduler._tick()

    db_session.refresh(source)
    assert _aware(source.next_run_at) == NOW + timedelta(minutes=15)  # its own override, not the global 360


def test_run_all_enabled_sources_ingests_every_enabled_source(db_session, monkeypatch):
    import app.services.jobs.greenhouse_connector as gh_module

    _gh_source(db_session, name="Acme")
    disabled = _gh_source(db_session, name="Disabled Co", is_enabled=False)

    jobs = [gh_job(1), gh_job(2, title="Data Engineer")]
    monkeypatch.setattr(
        gh_module.GreenhouseConnector, "fetch_jobs", lambda self, cfg, client=None: jobs
    )

    summary = scheduler.run_all_enabled_sources(db_session, trigger="schedule")

    assert summary["sources_run"] == 1  # only the enabled source
    assert summary["sources_failed"] == 0
    assert summary["created"] == 2
    assert disabled.is_enabled is False


def test_tick_is_noop_when_disabled(db_session, sql_engine):
    settings = scheduler.get_or_create_settings(db_session)
    assert settings.enabled is False
    scheduler._tick()
    refreshed = db_session.get(SchedulerSetting, SCHEDULER_SETTING_ID)
    assert refreshed.last_run_at is None


# ---------------------------------------------------------------------------
# Delete source / delete job / hide jobs
# ---------------------------------------------------------------------------

def test_delete_source_cascades_jobs_and_cleans_up_r2(db_session, monkeypatch):
    from app.services import storage

    deleted_keys = []
    monkeypatch.setattr(storage, "delete_job_description_html", lambda key: deleted_keys.append(key))

    source = _gh_source(db_session)
    handler, _ = gh_handler([[gh_job(1), gh_job(2)]])
    from app.services.jobs.ingestion_service import run_ingestion

    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)
    job = db_session.scalar(select(Job).where(Job.external_id == "1"))
    job.description_html_r2_key = "job-descriptions/fake.html"
    db_session.commit()

    delete_source(db_session, source)

    assert deleted_keys == ["job-descriptions/fake.html"]
    assert db_session.scalar(select(Job).where(Job.external_id == "1")) is None
    assert db_session.scalar(select(Job).where(Job.external_id == "2")) is None


def test_delete_job_removes_row_and_r2_object(db_session, monkeypatch):
    from app.services import storage

    deleted_keys = []
    monkeypatch.setattr(storage, "delete_job_description_html", lambda key: deleted_keys.append(key))

    source = _gh_source(db_session)
    handler, _ = gh_handler([[gh_job(1)]])
    from app.services.jobs.ingestion_service import run_ingestion

    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)
    job = db_session.scalar(select(Job).where(Job.external_id == "1"))
    job.description_html_r2_key = "job-descriptions/fake.html"
    db_session.commit()

    delete_job(db_session, job)

    assert deleted_keys == ["job-descriptions/fake.html"]
    assert db_session.scalar(select(Job).where(Job.external_id == "1")) is None


def test_set_jobs_hidden_for_source(db_session):
    source = _gh_source(db_session)
    handler, _ = gh_handler([[gh_job(1), gh_job(2)]])
    from app.services.jobs.ingestion_service import run_ingestion

    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)

    affected = set_jobs_hidden_for_source(db_session, source.id, True)
    assert affected == 2
    jobs = list(db_session.scalars(select(Job).where(Job.source_id == source.id)))
    assert all(j.is_hidden for j in jobs)

    affected = set_jobs_hidden_for_source(db_session, source.id, False)
    assert affected == 2
    db_session.expire_all()
    jobs = list(db_session.scalars(select(Job).where(Job.source_id == source.id)))
    assert all(not j.is_hidden for j in jobs)


def test_hidden_jobs_excluded_from_public_search(db_session):
    from app.services.jobs.search_service import JobFilters, search_jobs

    source = _gh_source(db_session)
    handler, _ = gh_handler([[gh_job(1), gh_job(2)]])
    from app.services.jobs.ingestion_service import run_ingestion

    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)
    job1 = db_session.scalar(select(Job).where(Job.external_id == "1"))
    job1.is_hidden = True
    db_session.commit()

    results, total = search_jobs(db_session, JobFilters())
    assert total == 1
    assert all(j.id != job1.id for j in results)


# ---------------------------------------------------------------------------
# Admin API: source delete, jobs list/hide/delete
# ---------------------------------------------------------------------------

def test_admin_delete_source_endpoint(client, auth_as, sql_engine, db_session):
    auth_as("admin-1", "admin@example.com", admin=True)
    source = _gh_source(db_session)
    db_session.commit()

    resp = client.delete(f"/api/v1/admin/job-sources/{source.id}")
    assert resp.status_code == 204
    assert client.get("/api/v1/admin/job-sources").json() == []


def test_admin_jobs_list_filter_hide_delete(client, auth_as, sql_engine, db_session):
    auth_as("admin-1", "admin@example.com", admin=True)
    source = _gh_source(db_session)
    handler, _ = gh_handler([[gh_job(1), gh_job(2)]])
    from app.services.jobs.ingestion_service import run_ingestion

    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)

    listed = client.get("/api/v1/admin/jobs")
    assert listed.status_code == 200
    body = listed.json()
    assert body["total"] == 2
    job_id = body["items"][0]["id"]

    hidden = client.patch(f"/api/v1/admin/jobs/{job_id}", json={"is_hidden": True})
    assert hidden.status_code == 200
    assert hidden.json()["is_hidden"] is True

    only_hidden = client.get("/api/v1/admin/jobs", params={"hidden": "true"})
    assert only_hidden.json()["total"] == 1

    deleted = client.delete(f"/api/v1/admin/jobs/{job_id}")
    assert deleted.status_code == 204
    assert client.get("/api/v1/admin/jobs").json()["total"] == 1


def test_admin_hide_source_jobs_bulk_endpoint(client, auth_as, sql_engine, db_session):
    auth_as("admin-1", "admin@example.com", admin=True)
    source = _gh_source(db_session)
    handler, _ = gh_handler([[gh_job(1), gh_job(2)]])
    from app.services.jobs.ingestion_service import run_ingestion

    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)

    resp = client.post(f"/api/v1/admin/job-sources/{source.id}/hide-jobs", params={"hidden": "true"})
    assert resp.status_code == 200
    assert resp.json()["jobs_affected"] == 2
    assert client.get("/api/v1/admin/jobs", params={"hidden": "true"}).json()["total"] == 2


# ---------------------------------------------------------------------------
# Old-job cleanup API
# ---------------------------------------------------------------------------

def test_job_cleanup_endpoints_require_admin(client, auth_as, sql_engine):
    auth_as("plain", "plain@example.com")
    assert client.get("/api/v1/admin/job-cleanup").status_code == 403
    assert client.patch("/api/v1/admin/job-cleanup", json={"enabled": True}).status_code == 403
    assert client.post("/api/v1/admin/job-cleanup/run", json={"max_age_days": 7}).status_code == 403


def test_job_cleanup_settings_default_off_and_update(client, auth_as, sql_engine):
    auth_as("admin-1", "admin@example.com", admin=True)
    data = client.get("/api/v1/admin/job-cleanup").json()
    assert data["enabled"] is False and data["max_age_days"] == 7
    assert data["eligible_count"] == 0 and data["total_jobs"] == 0

    resp = client.patch("/api/v1/admin/job-cleanup", json={"enabled": True, "max_age_days": 30})
    assert resp.status_code == 200, resp.text
    assert resp.json()["enabled"] is True and resp.json()["max_age_days"] == 30
    assert client.patch("/api/v1/admin/job-cleanup", json={"max_age_days": 0}).status_code == 422


def test_job_cleanup_preview_and_run(client, auth_as, sql_engine, db_session, monkeypatch):
    from app.routers import admin_jobs

    src = _gh_source(db_session)
    handler, _ = gh_handler([[gh_job(1), gh_job(2, title="PM")]])
    from app.services.jobs.ingestion_service import run_ingestion
    run_ingestion(db_session, src, client=mock_client(handler), now=NOW)
    jobs = list(db_session.scalars(select(Job).order_by(Job.external_id)))
    now = datetime.now(timezone.utc)
    jobs[0].posted_at = now - timedelta(days=10)
    jobs[1].posted_at = now - timedelta(days=1)
    db_session.commit()

    auth_as("admin-1", "admin@example.com", admin=True)
    assert client.get("/api/v1/admin/job-cleanup?days=7").json()["eligible_count"] == 1
    assert client.get("/api/v1/admin/job-cleanup?days=30").json()["eligible_count"] == 0

    # Run synchronously instead of in a thread so the test can assert on it.
    monkeypatch.setattr(admin_jobs.threading, "Thread",
                        lambda target, args, daemon: type("T", (), {"start": lambda self: target(*args)})())
    monkeypatch.setattr(admin_jobs, "session_scope", lambda: _Ctx(db_session))
    resp = client.post("/api/v1/admin/job-cleanup/run", json={"max_age_days": 7})
    assert resp.status_code == 202
    db_session.expire_all()
    assert [j.external_id for j in db_session.scalars(select(Job))] == [jobs[1].external_id]
    after = client.get("/api/v1/admin/job-cleanup").json()
    assert "Manual: deleted 1 job(s)" in after["last_summary"]


class _Ctx:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, *exc):
        return False


def test_only_one_server_holds_the_collector_lease(db_session, monkeypatch):
    from datetime import timedelta
    from app.services import scheduler as sched
    now = sched.utcnow()
    monkeypatch.setattr(sched, "INSTANCE_ID", "laptop:1:aaaa")
    assert sched.claim_lease(db_session, now) is True
    assert sched.claim_lease(db_session, now + timedelta(seconds=30)) is True  # renew own lease

    monkeypatch.setattr(sched, "INSTANCE_ID", "prod:2:bbbb")
    assert sched.claim_lease(db_session, now + timedelta(seconds=60)) is False  # laptop still holds it
    # Laptop stopped renewing: once the lease expires production takes over.
    assert sched.claim_lease(db_session, now + timedelta(seconds=sched.LEASE_SECONDS + 60)) is True

    monkeypatch.setattr(sched, "INSTANCE_ID", "laptop:1:aaaa")
    assert sched.claim_lease(db_session, now + timedelta(seconds=sched.LEASE_SECONDS + 90)) is False
    monkeypatch.setattr(sched, "INSTANCE_ID", "prod:2:bbbb")
    sched.release_lease(db_session)
    monkeypatch.setattr(sched, "INSTANCE_ID", "laptop:1:aaaa")
    assert sched.claim_lease(db_session, now + timedelta(seconds=sched.LEASE_SECONDS + 120)) is True
