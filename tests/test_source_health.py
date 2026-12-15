"""Scraper reliability: classification, circuit breaker, 304s, monitoring."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import select

from app import config
from app.db.job_models import Job, JobSource, Notification
from app.db.models import User
from app.services import scheduler
from app.services.jobs import failure_classifier as fc
from app.services.jobs.ats_connectors import AshbyConnector, SmartRecruitersConnector
from app.services.jobs.base_connector import ConnectorConfigError, ConnectorFetchError
from app.services.jobs.failure_classifier import FailureClass
from app.services.jobs.greenhouse_connector import GreenhouseConnector
from app.services.jobs.http_client import NOT_MODIFIED, ConnectorHTTPError, get_json
from app.services.jobs.ingestion_service import (
    _apply_breaker,
    create_source,
    due_sources,
    reset_source_health,
    run_ingestion,
    source_is_runnable,
)
from app.services.jobs.safe_fetch import FetchBlocked
from tests.jobs_helpers import gh_job, mock_client

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)


def _source(db, name="Acme", provider="greenhouse", configuration=None):
    return create_source(db, name=name, provider=provider,
                         configuration=configuration or {"board_token": name.lower(), "company_name": name})


def _aware(value):
    return value.replace(tzinfo=timezone.utc) if value and value.tzinfo is None else value


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("status,expected", [
    (200, FailureClass.SUCCESS), (429, FailureClass.RATE_LIMITED), (401, FailureClass.AUTHENTICATION_REQUIRED),
    (403, FailureClass.ACCESS_DENIED), (404, FailureClass.SOURCE_UNAVAILABLE),
    (503, FailureClass.SOURCE_UNAVAILABLE), (418, FailureClass.UNKNOWN_ERROR),
])
def test_status_classification(status, expected):
    assert fc.classify_status(status) == expected
    assert fc.classify_status(status, challenge="Cloudflare bot challenge") == FailureClass.CHALLENGE_REQUIRED


def test_exception_classification_follows_the_cause_chain():
    try:
        try:
            raise ConnectorHTTPError("HTTP 403", 403)
        except ConnectorHTTPError as inner:
            raise ConnectorFetchError("Greenhouse request failed: HTTP 403") from inner
    except ConnectorFetchError as outer:
        assert fc.classify_exception(outer) == FailureClass.ACCESS_DENIED
    assert fc.classify_exception(ConnectorConfigError("bad")) == FailureClass.CONFIGURATION_ERROR
    assert fc.classify_exception(FetchBlocked("Cloudflare bot challenge; not bypassed")) == FailureClass.CHALLENGE_REQUIRED
    assert fc.classify_exception(FetchBlocked("The site is rate-limiting requests (HTTP 429); try later.")) == FailureClass.RATE_LIMITED
    assert fc.classify_exception(FetchBlocked("Could not connect (ConnectTimeout).")) == FailureClass.NETWORK_ERROR
    assert fc.classify_exception(KeyError("x")) == FailureClass.UNKNOWN_ERROR


def test_breaker_policy():
    assert fc.breaker_decision(FailureClass.SUCCESS, 0).status == "active"
    for permanent in (FailureClass.ACCESS_DENIED, FailureClass.CHALLENGE_REQUIRED, FailureClass.AUTHENTICATION_REQUIRED):
        decision = fc.breaker_decision(permanent, 1)
        assert decision.status == "blocked" and decision.needs_manual_intervention
    first = fc.breaker_decision(FailureClass.NETWORK_ERROR, 1)
    second = fc.breaker_decision(FailureClass.NETWORK_ERROR, 2)
    assert first.status == second.status == "temporarily_unavailable" and second.cooldown > first.cooldown
    assert fc.breaker_decision(FailureClass.RATE_LIMITED, fc.FAILURE_LIMIT).status == "blocked"
    assert fc.breaker_decision(FailureClass.NETWORK_ERROR, 50).cooldown <= timedelta(hours=12)  # bounded
    assert fc.breaker_decision(FailureClass.NETWORK_ERROR, fc.FAILURE_LIMIT).status == "blocked"
    limited = fc.breaker_decision(FailureClass.RATE_LIMITED, 1, retry_after=7200)
    assert limited.status == "temporarily_unavailable" and limited.cooldown == timedelta(hours=2)
    assert fc.breaker_decision(FailureClass.CONFIGURATION_ERROR, 1).needs_manual_intervention


# ---------------------------------------------------------------------------
# HTTP client: challenges and denials are never retried
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("response,expected", [
    (httpx.Response(403, headers={"cf-mitigated": "challenge"}), FailureClass.CHALLENGE_REQUIRED),
    (httpx.Response(403), FailureClass.ACCESS_DENIED),
    (httpx.Response(401), FailureClass.AUTHENTICATION_REQUIRED),
    (httpx.Response(202, content=b""), FailureClass.CHALLENGE_REQUIRED),
])
def test_blocked_responses_stop_after_one_request(response, expected):
    calls, sleeps = {"n": 0}, []

    def handler(request):
        calls["n"] += 1
        return response

    with pytest.raises(ConnectorHTTPError) as raised:
        get_json("https://x.io/a", client=mock_client(handler), max_retries=4, sleep=sleeps.append)
    assert raised.value.failure_class == expected
    assert calls["n"] == 1 and sleeps == []


def test_retries_are_bounded_for_transient_failures():
    calls, sleeps = {"n": 0}, []

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503)

    with pytest.raises(ConnectorHTTPError) as raised:
        get_json("https://x.io/a", client=mock_client(handler), max_retries=2, sleep=sleeps.append)
    assert calls["n"] == 3 and sleeps == [1, 2]
    assert raised.value.failure_class == FailureClass.SOURCE_UNAVAILABLE


def test_rate_limit_error_carries_retry_after():
    handler = lambda request: httpx.Response(429, headers={"Retry-After": "12"})  # noqa: E731
    with pytest.raises(ConnectorHTTPError) as raised:
        get_json("https://x.io/a", client=mock_client(handler), max_retries=0, sleep=lambda _: None)
    assert raised.value.failure_class == FailureClass.RATE_LIMITED and raised.value.retry_after == 12.0


def test_conditional_request_sends_validators_and_handles_304():
    seen = []

    def handler(request):
        seen.append(request.headers.get("if-none-match"))
        if request.headers.get("if-none-match") == '"v1"':
            return httpx.Response(304)
        return httpx.Response(200, json={"ok": 1}, headers={"ETag": '"v1"'})

    validators: dict = {}
    client = mock_client(handler)
    assert get_json("https://x.io/a", client=client, validators=validators) == {"ok": 1}
    assert validators == {"etag": '"v1"'}
    assert get_json("https://x.io/a", client=client, validators=validators) is NOT_MODIFIED
    assert seen == [None, '"v1"']


def test_host_pacing_spaces_requests_to_the_same_host():
    from app.services.jobs.http_client import pacer

    pacer.reset()
    sleeps = []
    client = mock_client(lambda request: httpx.Response(200, json={}))
    for _ in range(3):
        get_json("https://paced.example/a", client=client, min_interval=5.0, sleep=sleeps.append)
    get_json("https://other.example/a", client=client, min_interval=5.0, sleep=sleeps.append)
    assert len(sleeps) == 2 and all(4.0 < s <= 10.0 for s in sleeps)
    pacer.reset()


# ---------------------------------------------------------------------------
# Ingestion: breaker state, isolation between sources, 304s
# ---------------------------------------------------------------------------
def _blocked_client(status=403, headers=None):
    return mock_client(lambda request: httpx.Response(status, headers=headers or {}))


def test_challenge_blocks_the_source_and_keeps_its_jobs(db_session):
    source = _source(db_session)
    ok = mock_client(lambda r: httpx.Response(200, json={"jobs": [gh_job(1), gh_job(2, title="Data Engineer")]}))
    first = run_ingestion(db_session, source, client=ok, now=NOW)
    assert first.status == "succeeded" and first.failure_class == "SUCCESS"

    blocked = run_ingestion(db_session, source, client=_blocked_client(403, {"cf-mitigated": "challenge"}),
                            now=NOW + timedelta(hours=1))
    assert blocked.status == "failed" and blocked.failure_class == "CHALLENGE_REQUIRED"
    db_session.refresh(source)
    assert source.source_status == "blocked" and source.consecutive_failures == 1
    assert source.last_failure_class == "CHALLENGE_REQUIRED"
    assert _aware(source.cooldown_until) > NOW + timedelta(hours=1)
    # A failed run never expires or deletes anything.
    assert {j.status for j in db_session.scalars(select(Job))} == {"active"}
    runnable, reason = source_is_runnable(source, NOW + timedelta(hours=2))
    assert not runnable and "CHALLENGE_REQUIRED" in reason


def test_success_closes_the_breaker(db_session):
    source = _source(db_session)
    run_ingestion(db_session, source, client=_blocked_client(503), now=NOW)
    db_session.refresh(source)
    assert source.source_status == "temporarily_unavailable" and source.cooldown_until is not None
    ok = mock_client(lambda r: httpx.Response(200, json={"jobs": [gh_job(1)]}))
    run_ingestion(db_session, source, client=ok, now=NOW + timedelta(days=1))
    db_session.refresh(source)
    assert (source.source_status, source.consecutive_failures, source.cooldown_until) == ("active", 0, None)
    assert source.last_failure_class is None


def test_one_blocked_source_does_not_stop_the_others(db_session, monkeypatch):
    bad = _source(db_session, "Blocked")
    good = _source(db_session, "Good")

    def fetch(self, cfg, client=None):
        if cfg["board_token"] == "blocked":
            raise ConnectorFetchError("Greenhouse request failed: HTTP 403") from ConnectorHTTPError("HTTP 403", 403)
        return [gh_job(7)]

    monkeypatch.setattr(GreenhouseConnector, "fetch_jobs", fetch)
    summary = scheduler.run_sources(db_session, [bad, good], trigger="schedule",
                                    default_interval_minutes=60, now=NOW)
    assert summary["sources_run"] == 2 and summary["sources_failed"] == 1 and summary["created"] == 1
    db_session.refresh(bad)
    db_session.refresh(good)
    assert bad.source_status == "blocked" and good.source_status == "active"

    # The scheduler now leaves the blocked source alone entirely.
    later = NOW + timedelta(days=3)
    assert [s.name for s in due_sources(db_session, default_interval_minutes=60, now=later)] == ["Good"]
    calls = []
    monkeypatch.setattr(GreenhouseConnector, "fetch_jobs",
                        lambda self, cfg, client=None: calls.append(cfg["board_token"]) or [gh_job(7)])
    skipped = scheduler.run_sources(db_session, [bad, good], trigger="schedule",
                                    default_interval_minutes=60, now=later)
    assert calls == ["good"] and skipped["sources_skipped"] == 1

    reset_source_health(db_session, bad)
    assert bad.source_status == "active" and source_is_runnable(bad, later)[0]


def test_not_modified_run_keeps_jobs_fresh_without_refetching(db_session):
    source = _source(db_session)
    bodies = {"n": 0}

    def handler(request):
        if request.headers.get("if-none-match") == '"board-v1"':
            return httpx.Response(304)
        bodies["n"] += 1
        return httpx.Response(200, json={"jobs": [gh_job(1)]}, headers={"ETag": '"board-v1"'})

    client = mock_client(handler)
    run_ingestion(db_session, source, client=client, now=NOW)
    db_session.refresh(source)
    assert source.configuration["_http_validators"] == {"etag": '"board-v1"'}

    later = NOW + timedelta(days=2)
    second = run_ingestion(db_session, source, client=client, now=later)
    assert second.status == "succeeded" and "304" in (second.notes or "")
    assert (second.records_fetched, second.records_created) == (0, 0) and bodies["n"] == 1
    job = db_session.scalar(select(Job))
    assert job.status == "active" and _aware(job.last_seen_at) == later  # not drifting to expiry


def test_hiringcafe_stops_and_notifies_admins_after_three_failures_in_a_row(db_session, monkeypatch):
    from app.services.jobs.hiringcafe_connector import HiringCafeConnector

    source = create_source(db_session, name="HC", provider="hiringcafe", configuration={"days": 7})

    def boom(self, url, **kwargs):
        raise ConnectorFetchError("RezJd aggregator request failed after 5 attempts (HTTP 403).")

    monkeypatch.setattr(HiringCafeConnector, "_get", boom)
    run = run_ingestion(db_session, source, now=NOW)
    db_session.refresh(source)
    assert run.status == "failed" and run.failure_class == "ACCESS_DENIED"
    # One 403 does not stop it ...
    assert source.source_status == "active" and source.cooldown_until is None
    assert source_is_runnable(source, NOW)[0]

    admin = User(firebase_uid="admin-uid", email="Boss@Example.com")
    db_session.add_all([admin, User(firebase_uid="someone", email="user@example.com")])
    db_session.commit()
    monkeypatch.setattr(config, "ADMIN_UIDS", frozenset())
    monkeypatch.setattr(config, "ADMIN_EMAILS", frozenset({"boss@example.com"}))

    run_ingestion(db_session, source, now=NOW)
    assert source.source_status == "active" and not db_session.scalars(select(Notification)).all()
    # ... the third in a row does, and only the admin is told, once.
    run_ingestion(db_session, source, now=NOW)
    run_ingestion(db_session, source, now=NOW)  # e.g. a manual retry that fails again
    db_session.refresh(source)
    assert source.source_status == "blocked"
    notes = db_session.scalars(select(Notification)).all()
    assert [(n.user_id, n.type) for n in notes] == [(admin.id, "scraper_stopped")]
    assert "3 time(s)" in notes[0].message
    assert due_sources(db_session, default_interval_minutes=60, now=NOW + timedelta(days=9)) == []

    reset_source_health(db_session, source)
    assert source.source_status == "active" and source.consecutive_failures == 0


def test_hiringcafe_run_that_saved_jobs_breaks_the_failure_streak():
    source = JobSource(provider="hiringcafe", source_status="active", consecutive_failures=2)
    _apply_breaker(source, FailureClass.ACCESS_DENIED, NOW, None, made_progress=True)
    assert (source.source_status, source.consecutive_failures) == ("active", 0)


# ---------------------------------------------------------------------------
# New public-board connectors
# ---------------------------------------------------------------------------
def test_ashby_connector_fetches_and_normalizes():
    conn = AshbyConnector()
    cfg = conn.validate_config({"board": "acme", "company_name": "Acme"})
    assert conn.endpoint(cfg) == "https://api.ashbyhq.com/posting-api/job-board/acme"
    payload = {"jobs": [
        {"id": "a1", "title": "Platform Engineer", "jobUrl": "https://jobs.ashbyhq.com/acme/a1",
         "location": "Berlin, Germany", "employmentType": "FullTime", "isRemote": True,
         "descriptionHtml": "<p>Python and Kubernetes.</p>", "publishedAt": "2026-10-01T00:00:00Z"},
        {"id": "a2", "title": "Hidden", "jobUrl": "https://jobs.ashbyhq.com/acme/a2", "isListed": False},
    ]}
    records = conn.fetch_jobs(cfg, client=mock_client(lambda r: httpx.Response(200, json=payload)))
    assert len(records) == 1
    job = conn.normalize_job(records[0], cfg)
    assert (job.external_id, job.company_name, job.workplace_type) == ("a1", "Acme", "remote")
    assert "Kubernetes" in job.required_skills
    with pytest.raises(ConnectorConfigError):
        conn.validate_config({"board": "acme"})
    with pytest.raises(ConnectorFetchError):
        conn.fetch_jobs(cfg, client=mock_client(lambda r: httpx.Response(404)))


def test_smartrecruiters_connector_paginates():
    conn = SmartRecruitersConnector()
    cfg = conn.validate_config({"company_id": "AcmeInc", "company_name": "Acme"})
    offsets = []

    def handler(request):
        offset = int(request.url.params["offset"])
        offsets.append(offset)
        items = [{"id": f"p{offset + i}", "name": f"Role {offset + i}",
                  "location": {"city": "Pune", "country": "in"}} for i in range(100 if offset == 0 else 3)]
        return httpx.Response(200, json={"content": items, "totalFound": 103})

    records = conn.fetch_jobs(cfg, client=mock_client(handler))
    assert offsets == [0, 100] and len(records) == 103
    assert records[0].application_url == "https://jobs.smartrecruiters.com/AcmeInc/p0"


def test_health_check_reports_a_classified_outcome():
    conn = GreenhouseConnector()
    ok = conn.health_check({"board_token": "acme"},
                           client=mock_client(lambda r: httpx.Response(200, json={"jobs": [gh_job(1)]})))
    assert ok == {"ok": True, "failure_class": "SUCCESS", "jobs_found": 1}
    blocked = conn.health_check({"board_token": "acme"}, client=_blocked_client(403))
    assert blocked["ok"] is False and blocked["failure_class"] == "ACCESS_DENIED"
    assert conn.health_check({}, client=None)["failure_class"] == "CONFIGURATION_ERROR"


# ---------------------------------------------------------------------------
# Admin monitoring API
# ---------------------------------------------------------------------------
def test_admin_health_summary_and_manual_reset(client, auth_as, sql_engine, db_session, monkeypatch):
    monkeypatch.setattr("app.config.JOB_INGESTION_ENABLED", True)
    good = _source(db_session, "Good")
    bad = _source(db_session, "Blocked")
    run_ingestion(db_session, good, client=mock_client(lambda r: httpx.Response(200, json={"jobs": [gh_job(1)]})))
    run_ingestion(db_session, bad, client=_blocked_client(403))

    auth_as("admin-1", "admin@example.com", admin=True)
    health = client.get("/api/v1/admin/job-sources/health").json()
    assert (health["total_sources"], health["healthy_sources"], health["blocked_sources"]) == (2, 1, 1)
    assert health["needs_manual_intervention"][0]["failure_class"] == "ACCESS_DENIED"
    assert health["last_7_days"]["runs"] == 2 and health["last_7_days"]["failed_runs"] == 1
    assert health["last_7_days"]["outcomes"] == {"SUCCESS": 1, "ACCESS_DENIED": 1}

    listed = {s["name"]: s for s in client.get("/api/v1/admin/job-sources").json()}
    assert listed["Blocked"]["needs_manual_intervention"] is True
    assert listed["Blocked"]["last_failure_class"] == "ACCESS_DENIED"
    assert not any(key.startswith("_") for key in listed["Good"]["configuration"])

    # A blocked source is not re-requested on demand...
    refused = client.post(f"/api/v1/admin/job-sources/{bad.id}/ingest")
    assert refused.status_code == 409 and "cooling down" in refused.json()["detail"]
    # ...until an admin explicitly resets it.
    reset = client.post(f"/api/v1/admin/job-sources/{bad.id}/reset-health")
    assert reset.status_code == 200 and reset.json()["source_status"] == "active"

    failed = client.get("/api/v1/admin/job-ingestion-runs?failed_only=true").json()
    assert len(failed) == 1 and failed[0]["failure_class"] == "ACCESS_DENIED"
    assert failed[0]["duration_seconds"] is not None
    providers = client.get("/api/v1/admin/job-sources/providers").json()
    assert "ashby" in providers["providers"] and "access" in providers["info"]["greenhouse"]


def test_detect_identifies_ats_from_url_evidence_only(client, auth_as, sql_engine, monkeypatch):
    monkeypatch.setattr("app.services.jobs.safe_fetch.resolver", lambda host: ["93.184.216.34"])
    auth_as("admin-1", "admin@example.com", admin=True)
    found = client.post("/api/v1/admin/job-sources/detect",
                        json={"url": "https://boards.greenhouse.io/acme"}).json()
    assert found["detected"] and (found["provider"], found["identifier"], found["evidence"]) == (
        "greenhouse", "acme", "url")
    assert found["suggested_configuration"] == {"board_token": "acme"}
    refused = client.post("/api/v1/admin/job-sources/detect", json={"url": "https://www.linkedin.com/jobs"})
    assert refused.status_code == 422
    internal = client.post("/api/v1/admin/job-sources/detect", json={"url": "http://localhost/careers"})
    assert internal.status_code == 422
