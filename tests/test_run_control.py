"""Admin pause / resume / stop of an in-progress ingestion run."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.db.job_models import Job, JobIngestionRun
from app.services.jobs import run_control
from app.services.jobs.hiringcafe_connector import HiringCafeConnector
from app.services.jobs.ingestion_service import create_source, run_ingestion, start_run

NOW = datetime(2026, 10, 24, 12, 0, tzinfo=timezone.utc)


def _hit(rid: str) -> dict:
    return {
        "requisition_id": rid, "objectID": rid, "apply_url": f"https://hiringcafe.com/job/x-{rid}",
        "job_information": {"title": f"Engineer {rid}"},
        "v5_processed_job_data": {"company_name": "Acme"},
    }


def _page(hits: list[dict], *, is_last: bool) -> str:
    props = {"ssrHits": hits, "ssrPageSize": len(hits), "ssrTotalCount": 99, "ssrIsLastPage": is_last}
    links = "".join(f'<a href="/job/x-{h["requisition_id"]}">j</a>' for h in hits)
    data = json.dumps({"props": {"pageProps": props}})
    return f'<html>{links}<script id="__NEXT_DATA__" type="application/json">{data}</script></html>'


@pytest.fixture()
def hc_source(db_session):
    return create_source(db_session, name="HC", provider="hiringcafe",
                         configuration={"days": 0, "max_pages": 0, "fetch_details": True})


@pytest.fixture()
def admin(sql_engine):
    """A second session, as the admin's request would use."""
    session = sessionmaker(bind=sql_engine, autoflush=False, expire_on_commit=False)()
    yield session
    session.close()


@pytest.fixture(autouse=True)
def _no_poll_delay(monkeypatch):
    monkeypatch.setattr(run_control, "_POLL_SECONDS", 0.0)


def _running_run_id(db) -> object:
    return db.scalar(select(JobIngestionRun.id).where(JobIngestionRun.status == "running"))


def test_stop_mid_page_keeps_jobs_already_scraped(db_session, admin, hc_source, monkeypatch):
    pages = {"n": 0}

    def fake_get(self, url, **kw):
        pages["n"] += 1
        return _page([_hit("a"), _hit("b"), _hit("c")], is_last=False)

    def fake_description(self, hit):
        if hit["requisition_id"] == "a":
            run_control.request_control(admin, _running_run_id(admin), "stop")
        return {"job_information": {"description": "<p>Role.</p>"}}

    monkeypatch.setattr(HiringCafeConnector, "_get", fake_get)
    monkeypatch.setattr(HiringCafeConnector, "_fetch_description", fake_description)

    run = run_ingestion(db_session, hc_source, now=NOW)

    assert pages["n"] == 1                      # never went on to page 1
    assert run.status == "partial"
    assert run.failure_class == run_control.STOPPED_BY_ADMIN
    assert run.records_created == 1             # job "a" saved, "b"/"c" not scraped
    assert db_session.scalar(select(Job.external_id)) == "a"
    assert "Stopped by an admin" in run.notes
    assert hc_source.consecutive_failures == 0  # stopping is not a source failure


def test_pause_blocks_until_resume_then_finishes(db_session, admin, hc_source, monkeypatch):
    def fake_get(self, url, **kw):
        return _page([_hit("a"), _hit("b")], is_last=True)

    def fake_description(self, hit):
        if hit["requisition_id"] == "a":
            run_control.request_control(admin, _running_run_id(admin), "pause")
        return {"job_information": {"description": "<p>Role.</p>"}}

    sleeps: list[float] = []
    notes_while_paused: list[str] = []

    def fake_sleep(seconds):
        # The scraper is now parked in the pause loop: check what the admin
        # sees, then press Resume.
        sleeps.append(seconds)
        run_id = _running_run_id(admin)
        admin.expire_all()
        run = admin.get(JobIngestionRun, run_id)
        assert run_control.control_state(run) == "paused"
        notes_while_paused.append(run.notes or "")
        run_control.request_control(admin, run_id, "resume")

    monkeypatch.setattr(HiringCafeConnector, "_get", fake_get)
    monkeypatch.setattr(HiringCafeConnector, "_fetch_description", fake_description)
    monkeypatch.setattr(run_control.time, "sleep", fake_sleep)

    run = run_ingestion(db_session, hc_source, now=NOW)

    assert len(sleeps) == 1
    assert "Paused by an admin" in notes_while_paused[0]
    assert run.status == "succeeded"
    assert run.failure_class == "SUCCESS"
    assert run.records_created == 2


def test_stop_while_paused(db_session, admin, hc_source, monkeypatch):
    monkeypatch.setattr(HiringCafeConnector, "_get",
                        lambda self, url, **kw: _page([_hit("a"), _hit("b")], is_last=True))

    def fake_description(self, hit):
        if hit["requisition_id"] == "a":
            run_control.request_control(admin, _running_run_id(admin), "pause")
        return {"job_information": {"description": "<p>Role.</p>"}}

    monkeypatch.setattr(HiringCafeConnector, "_fetch_description", fake_description)
    monkeypatch.setattr(run_control.time, "sleep",
                        lambda s: run_control.request_control(admin, _running_run_id(admin), "stop"))

    run = run_ingestion(db_session, hc_source, now=NOW)
    assert run.failure_class == run_control.STOPPED_BY_ADMIN
    assert run.records_created == 1


def test_control_rules(db_session, admin, hc_source):
    run = start_run(db_session, hc_source, "admin")
    assert run_control.control_state(run) is None

    paused = run_control.request_control(admin, run.id, "pause")
    assert run_control.control_state(paused) == "paused"
    resumed = run_control.request_control(admin, run.id, "resume")
    assert run_control.control_state(resumed) is None

    stopping = run_control.request_control(admin, run.id, "stop")
    assert run_control.control_state(stopping) == "stopping"
    with pytest.raises(run_control.RunNotRunning):
        run_control.request_control(admin, run.id, "resume")   # a stop can't be undone

    stopping.status = "failed"
    admin.commit()
    with pytest.raises(run_control.RunNotRunning):
        run_control.request_control(admin, run.id, "pause")
    with pytest.raises(LookupError):
        import uuid
        run_control.request_control(admin, uuid.uuid4(), "stop")


def test_admin_pause_resume_stop_endpoints(client, auth_as, db_session, hc_source):
    run = start_run(db_session, hc_source, "admin")
    base = f"/api/v1/admin/job-ingestion-runs/{run.id}"

    auth_as("user-1", "user@example.com", admin=False)
    assert client.post(f"{base}/stop").status_code == 403

    auth_as("admin-1", "admin@example.com", admin=True)
    paused = client.post(f"{base}/pause")
    assert paused.status_code == 200
    assert paused.json()["control"] == "paused" and paused.json()["failure_class"] is None
    listed = client.get("/api/v1/admin/job-ingestion-runs").json()
    assert listed[0]["control"] == "paused"
    assert client.post(f"{base}/resume").json()["control"] is None
    assert client.post(f"{base}/stop").json()["control"] == "stopping"
    assert client.post(f"{base}/resume").status_code == 409
    assert client.post("/api/v1/admin/job-ingestion-runs/00000000-0000-0000-0000-000000000000/stop").status_code == 404
