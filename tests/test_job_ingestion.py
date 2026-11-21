"""Ingestion, deduplication, staleness and retention (mocked HTTP, SQLite)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import func, select

from app.db.job_models import Job, JobIngestionRun, JobSkill, SavedJob
from app.db.models import User
from app.services.jobs.base_connector import NormalizedJob
from app.services.jobs.deduplication import DuplicateResolver
from app.services.jobs.hiringcafe_connector import HiringCafeConnector
from app.services.jobs.ingestion_service import (
    IngestionInProgress,
    _known_detailed_descriptions,
    create_source,
    expire_stale_jobs,
    mark_orphaned_runs_failed,
    purge_old_records,
    run_ingestion,
    start_run,
)
from tests.jobs_helpers import gh_handler, gh_job, mock_client

NOW = datetime(2026, 10, 24, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def gh_source(db_session):
    return create_source(db_session, name="Acme", provider="greenhouse",
                         configuration={"board_token": "acme", "company_name": "Acme"})


@pytest.fixture()
def hc_source(db_session):
    return create_source(db_session, name="HC", provider="hiringcafe",
                         configuration={"days": 7, "fetch_details": True})


def _hc_page_html(hit: dict, *, is_last: bool = True) -> str:
    page_props = {"ssrHits": [hit], "ssrPageSize": 1, "ssrTotalCount": 1, "ssrIsLastPage": is_last}
    next_data = {"props": {"pageProps": page_props}}
    link = f'<a href="/job/x-{hit["requisition_id"]}">j</a>'
    return f'<html>{link}<script id="__NEXT_DATA__" type="application/json">{json.dumps(next_data)}</script></html>'


def _count(db, model, *where) -> int:
    return db.scalar(select(func.count()).select_from(model).where(*where)) or 0


def test_first_run_creates_jobs_and_skills(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1), gh_job(2, title="Data Engineer", location="Berlin")]])
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    assert run.status == "succeeded"
    assert (run.records_fetched, run.records_created, run.records_updated) == (2, 2, 0)
    assert _count(db_session, Job) == 2
    assert _count(db_session, JobSkill) > 0
    assert gh_source.last_successful_at is not None and gh_source.last_error_summary is None


def test_ingestion_is_idempotent(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1), gh_job(2, title="Data Engineer")]])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    first_seen = db_session.scalar(select(Job.first_seen_at).where(Job.external_id == "1"))
    skills_before = _count(db_session, JobSkill)
    run2 = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW + timedelta(hours=6))
    assert (run2.records_created, run2.records_updated, run2.records_unchanged) == (0, 0, 2)
    assert _count(db_session, Job) == 2
    assert _count(db_session, JobSkill) == skills_before
    job = db_session.scalar(select(Job).where(Job.external_id == "1"))
    assert job.first_seen_at.replace(tzinfo=timezone.utc) == first_seen.replace(tzinfo=timezone.utc)
    assert job.last_seen_at.replace(tzinfo=timezone.utc) == NOW + timedelta(hours=6)


def test_changed_content_updates_existing_record_and_keeps_saved_jobs(db_session, gh_source):
    handler, _ = gh_handler([
        [gh_job(1, title="Backend Engineer")],
        [gh_job(1, title="Senior Backend Engineer", content="&lt;p&gt;Now with Go and Rust.&lt;/p&gt;")],
    ])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    job = db_session.scalar(select(Job))
    user = User(firebase_uid="u1")
    db_session.add(user)
    db_session.flush()
    db_session.add(SavedJob(user_id=user.id, job_id=job.id, notes="call recruiter"))
    db_session.commit()

    run2 = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW + timedelta(days=1))
    assert run2.records_updated == 1 and run2.records_created == 0
    db_session.expire_all()
    job = db_session.scalar(select(Job))
    assert job.title == "Senior Backend Engineer"
    assert job.seniority_level == "senior"
    assert set(job.required_skills) >= {"Go", "Rust"}
    saved = db_session.scalar(select(SavedJob))
    assert saved.job_id == job.id and saved.notes == "call recruiter"


def test_duplicate_external_ids_in_one_response_are_skipped(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1), gh_job(1)]])
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    assert run.records_created == 1 and run.records_skipped == 1


def test_invalid_records_do_not_block_valid_ones(db_session, gh_source):
    bad = {"id": 9, "title": "Bad", "absolute_url": "javascript:alert(1)"}
    handler, _ = gh_handler([[gh_job(1), bad]])
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    assert run.status == "partial"
    assert run.records_created == 1 and run.records_skipped == 1 and run.error_count == 1


def test_failed_fetch_records_error_and_never_expires(db_session, gh_source, monkeypatch):
    monkeypatch.setattr("app.config.JOB_INGESTION_MAX_RETRIES", 0)
    handler, _ = gh_handler([[gh_job(1)]])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)

    failing = mock_client(lambda r: httpx.Response(500))
    later = NOW + timedelta(days=30)
    run = run_ingestion(db_session, gh_source, client=failing, now=later)
    assert run.status == "failed" and run.error_count == 1
    assert "500" in run.error_summary
    assert gh_source.last_error_summary
    assert db_session.scalar(select(Job.status)) == "active"


def test_missing_jobs_expire_only_after_stale_threshold(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1), gh_job(2, title="Data Engineer")], [gh_job(1)]])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    # Job 2 disappears; within the 3-day Greenhouse threshold it stays active.
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW + timedelta(days=1))
    assert run.records_expired == 0
    assert db_session.scalar(select(Job.status).where(Job.external_id == "2")) == "active"
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW + timedelta(days=4))
    assert run.records_expired == 1
    assert db_session.scalar(select(Job.status).where(Job.external_id == "2")) == "expired"
    assert db_session.scalar(select(Job.status).where(Job.external_id == "1")) == "active"


def test_expired_job_reactivates_when_seen_again(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1)], [], [gh_job(1)]])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW + timedelta(days=5))
    assert db_session.scalar(select(Job.status)) == "expired"
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW + timedelta(days=6))
    assert run.records_updated == 1
    assert db_session.scalar(select(Job.status)) == "active"


def test_past_deadline_expires(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1, application_deadline="2026-10-01T00:00:00Z")]])
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    assert run.records_expired == 1
    assert db_session.scalar(select(Job.status)) == "expired"


def test_per_source_stale_days_override(db_session):
    source = create_source(db_session, name="Slow", provider="greenhouse",
                           configuration={"board_token": "slow", "stale_days": 10})
    handler, _ = gh_handler([[gh_job(1)], []])
    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)
    run_ingestion(db_session, source, client=mock_client(handler), now=NOW + timedelta(days=5))
    assert db_session.scalar(select(Job.status)) == "active"
    expire_stale_jobs(db_session, source, NOW + timedelta(days=11))
    assert db_session.scalar(select(Job.status)) == "expired"


def test_concurrent_run_is_refused(db_session, gh_source):
    start_run(db_session, gh_source, "cli")
    with pytest.raises(IngestionInProgress):
        start_run(db_session, gh_source, "admin")


def test_cross_source_duplicate_by_canonical_url(db_session, gh_source):
    lever = create_source(db_session, name="Acme Lever", provider="lever",
                          configuration={"site": "acme", "company_name": "Acme"})
    handler, _ = gh_handler([[gh_job(1)]])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    posting = [{"id": "lv-1", "text": "Backend Engineer",
                "hostedUrl": "https://boards.greenhouse.io/acme/jobs/1?utm_source=x",
                "categories": {"location": "Remote, India"}}]
    run = run_ingestion(db_session, lever, now=NOW,
                        client=mock_client(lambda r: httpx.Response(200, json=posting)))
    assert run.records_created == 0 and run.records_skipped == 1
    assert _count(db_session, Job) == 1
    assert db_session.scalar(select(Job.source_id)) == gh_source.id  # provenance kept


def test_cross_source_duplicate_by_company_title_location(db_session, gh_source):
    lever = create_source(db_session, name="Acme Lever", provider="lever",
                          configuration={"site": "acme", "company_name": "Acme Inc."})
    handler, _ = gh_handler([[gh_job(1, title="Backend Engineer", location="Berlin")]])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    posting = [{"id": "lv-9", "text": "Backend  engineer", "hostedUrl": "https://jobs.lever.co/acme/lv-9",
                "categories": {"location": "Berlin"}}]
    run_ingestion(db_session, lever, now=NOW, client=mock_client(lambda r: httpx.Response(200, json=posting)))
    assert _count(db_session, Job) == 1


def test_different_jobs_same_company_stay_separate(db_session, gh_source):
    handler, _ = gh_handler([[
        gh_job(1, title="Backend Engineer", location="Berlin"),
        gh_job(2, title="Backend Engineer", location="London"),
        gh_job(3, title="Frontend Engineer", location="Berlin"),
        gh_job(4, title="Backend Engineer", location="Berlin"),  # second opening, same source
    ]])
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    assert run.records_created == 4
    assert _count(db_session, Job) == 4


def test_resolver_priority_order(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1)]])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    item = NormalizedJob(external_id="1", title="Totally different", company_name="Other",
                         application_url="https://elsewhere.io/x").finalize()
    resolver = DuplicateResolver(db_session, gh_source.id, [item])
    assert resolver.resolve(item).reason == "external_id"


def test_purge_keeps_saved_and_active_jobs(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1), gh_job(2, title="Data Engineer"), gh_job(3, title="PM")]])
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    old = NOW - timedelta(days=400)
    jobs = {j.external_id: j for j in db_session.scalars(select(Job))}
    for ext in ("1", "2"):
        jobs[ext].status = "expired"
        jobs[ext].status_changed_at = old
    user = User(firebase_uid="saver")
    db_session.add(user)
    db_session.flush()
    db_session.add(SavedJob(user_id=user.id, job_id=jobs["2"].id))
    db_session.add(JobIngestionRun(source_id=gh_source.id, status="succeeded", started_at=old))
    db_session.commit()
    result = purge_old_records(db_session, NOW)
    assert result == {"jobs_deleted": 1, "runs_deleted": 1}
    assert sorted(db_session.scalars(select(Job.external_id))) == ["2", "3"]


def test_unexpected_connector_exception_is_recorded(db_session, gh_source, monkeypatch):
    from app.services.jobs import greenhouse_connector

    def boom(self, cfg, client=None):
        raise KeyError("surprise")

    monkeypatch.setattr(greenhouse_connector.GreenhouseConnector, "fetch_jobs", boom)
    run = run_ingestion(db_session, gh_source, now=NOW)
    assert run.status == "failed" and "KeyError" in run.error_summary


def test_run_ingestion_commits_live_progress_during_fetch(db_session, sql_engine, gh_source, monkeypatch):
    """The admin UI polls ``records_fetched`` while a run is still "running" -
    on_progress must commit durably mid-fetch, not just mutate in memory and
    rely on the final write at the end of run_ingestion."""
    from sqlalchemy.orm import sessionmaker

    from app.services.jobs import greenhouse_connector
    from app.services.jobs.base_connector import FetchResult

    reader = sessionmaker(bind=sql_engine, autoflush=False, expire_on_commit=False)()
    seen: list[int] = []

    def fake_fetch_result(self, cfg, *, client=None, on_progress=None, on_batch=None):
        on_progress(1)
        run = reader.scalar(select(JobIngestionRun).where(JobIngestionRun.source_id == gh_source.id))
        seen.append(run.records_fetched)
        on_progress(2)
        reader.expire_all()
        run = reader.scalar(select(JobIngestionRun).where(JobIngestionRun.source_id == gh_source.id))
        seen.append(run.records_fetched)
        return FetchResult([], True, [], {})

    monkeypatch.setattr(greenhouse_connector.GreenhouseConnector, "fetch_result", fake_fetch_result)
    try:
        run = run_ingestion(db_session, gh_source, now=NOW)
    finally:
        reader.close()

    assert seen == [1, 2]
    assert run.status == "succeeded"


def test_mark_orphaned_runs_failed(db_session, gh_source):
    stuck = start_run(db_session, gh_source, "admin")
    assert stuck.status == "running"

    affected = mark_orphaned_runs_failed(db_session)

    assert affected == 1
    db_session.refresh(stuck)
    assert stuck.status == "failed"
    assert stuck.completed_at is not None
    assert "restart" in stuck.error_summary

    # A fresh run can now start immediately - the stale guard is cleared.
    start_run(db_session, gh_source, "admin")


# ---------------------------------------------------------------------------
# HiringCafe: skip a redundant per-job description request on a repeat
# scrape of a job we already have, without losing the data (the dominant
# source of this connector's request volume, and 429s, on a recurring run).
# ---------------------------------------------------------------------------

def test_known_detailed_descriptions_only_includes_jobs_with_a_real_description(db_session, hc_source):
    db_session.add(Job(
        source_id=hc_source.id, external_id="r1", title="Backend Engineer", company_name="Acme",
        application_url="https://hiringcafe.com/job/x-r1", canonical_url="https://hiringcafe.com/job/x-r1",
        normalized_company_key="acme", normalized_title_key="backend engineer",
        normalized_location_key="", content_hash="h1", description_text="Great role.",
        first_seen_at=NOW, last_seen_at=NOW,
    ))
    db_session.add(Job(  # no description yet - must not show up as "known"
        source_id=hc_source.id, external_id="r2", title="Data Engineer", company_name="Acme",
        application_url="https://hiringcafe.com/job/x-r2", canonical_url="https://hiringcafe.com/job/x-r2",
        normalized_company_key="acme", normalized_title_key="data engineer",
        normalized_location_key="", content_hash="h2", description_text=None,
        first_seen_at=NOW, last_seen_at=NOW,
    ))
    db_session.commit()

    known = _known_detailed_descriptions(db_session, hc_source)

    assert set(known) == {"r1"}
    assert known["r1"]["description_text"] == "Great role."


def test_repeat_hiringcafe_run_skips_known_job_and_keeps_its_description(db_session, hc_source, monkeypatch):
    hit = {
        "requisition_id": "r1", "objectID": "r1", "apply_url": "https://hiringcafe.com/job/x-r1",
        "job_information": {"title": "Backend Engineer"},  # listing never carries the description
        "v5_processed_job_data": {"company_name": "Acme"},
    }
    html = _hc_page_html(hit)
    monkeypatch.setattr(HiringCafeConnector, "_get", lambda self, url, **kw: html)
    monkeypatch.setattr(
        HiringCafeConnector, "_fetch_description",
        lambda self, h: {"job_information": {"description": "<p>Great role.</p>"}},
    )

    run1 = run_ingestion(db_session, hc_source, now=NOW)
    assert run1.status == "succeeded" and run1.records_created == 1
    job = db_session.scalar(select(Job).where(Job.external_id == "r1"))
    assert job.description_text == "Great role."

    def boom(self, h):
        raise AssertionError("already-known job must not trigger another per-job request")

    monkeypatch.setattr(HiringCafeConnector, "_fetch_description", boom)
    run2 = run_ingestion(db_session, hc_source, now=NOW + timedelta(hours=6))

    assert run2.status == "succeeded"
    db_session.expire_all()
    job = db_session.scalar(select(Job).where(Job.external_id == "r1"))
    assert job.description_text == "Great role."  # preserved, not wiped to empty


# ---------------------------------------------------------------------------
# Incremental persistence: a page's jobs are saved as soon as that page is
# done, not only once the whole run finishes - so a run that fails partway
# through doesn't lose everything fetched before the failure.
# ---------------------------------------------------------------------------

def test_run_ingestion_marks_partial_and_keeps_saved_jobs_when_a_later_page_fails(
    db_session, hc_source, monkeypatch
):
    from app.services.jobs.base_connector import ConnectorFetchError

    page0_hit = {
        "requisition_id": "r1", "objectID": "r1", "apply_url": "https://hiringcafe.com/job/x-r1",
        "job_information": {"title": "Backend Engineer"},
        "v5_processed_job_data": {"company_name": "Acme"},
    }
    html0 = _hc_page_html(page0_hit, is_last=False)  # not the last page - the loop will try page 1 next
    calls = {"n": 0}

    def fake_get(self, url, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return html0
        raise ConnectorFetchError("RezJd aggregator request failed after 5 attempts (HTTP 429).")

    monkeypatch.setattr(HiringCafeConnector, "_get", fake_get)
    monkeypatch.setattr(
        HiringCafeConnector, "_fetch_description",
        lambda self, h: {"job_information": {"description": "<p>Great role.</p>"}},
    )
    hc_source.configuration = {**hc_source.configuration, "max_pages": 0}

    run = run_ingestion(db_session, hc_source, now=NOW)

    # Page 0's job was already saved via on_batch before page 1 blew up -
    # the run is "partial" (something saved, something failed), not a total
    # "failed" that would wrongly suggest nothing happened.
    assert run.status == "partial"
    assert run.records_created == 1
    assert "429" in run.error_summary
    job = db_session.scalar(select(Job).where(Job.external_id == "r1"))
    assert job is not None and job.description_text == "Great role."


# ---------------------------------------------------------------------------
# Old-job cleanup (admin-controlled)
# ---------------------------------------------------------------------------

def _enable_cleanup(db, days):
    from app.services.scheduler import get_or_create_settings
    settings = get_or_create_settings(db)
    settings.cleanup_enabled = True
    settings.cleanup_max_age_days = days
    db.commit()


def _seed_aged_jobs(db, gh_source):
    handler, _ = gh_handler([[gh_job(1), gh_job(2, title="Data Engineer"), gh_job(3, title="PM"), gh_job(4, title="QA")]])
    run_ingestion(db, gh_source, client=mock_client(handler), now=NOW)
    jobs = {j.external_id: j for j in db.scalars(select(Job))}
    jobs["1"].posted_at = NOW - timedelta(days=8)          # old -> deleted
    jobs["2"].posted_at = NOW - timedelta(days=30)         # old but saved -> kept
    jobs["3"].posted_at = NOW - timedelta(days=2)          # recent -> kept
    jobs["4"].posted_at = None                             # no date: falls back to first_seen_at
    jobs["4"].first_seen_at = NOW - timedelta(days=10)     # -> deleted
    user = User(firebase_uid="saver")
    db.add(user)
    db.flush()
    db.add(SavedJob(user_id=user.id, job_id=jobs["2"].id))
    db.commit()


def test_delete_jobs_older_than_keeps_saved_and_recent(db_session, gh_source):
    from app.services.jobs.ingestion_service import count_jobs_older_than, delete_jobs_older_than

    _seed_aged_jobs(db_session, gh_source)
    assert count_jobs_older_than(db_session, 7, NOW) == 2
    assert delete_jobs_older_than(db_session, 7, NOW) == 2
    assert sorted(db_session.scalars(select(Job.external_id))) == ["2", "3"]


def test_run_job_cleanup_records_summary(db_session, gh_source):
    from app.services.scheduler import get_or_create_settings, run_job_cleanup

    _seed_aged_jobs(db_session, gh_source)
    assert run_job_cleanup(db_session, days=7, trigger="Manual") >= 2
    settings = get_or_create_settings(db_session)
    assert settings.cleanup_last_run_at is not None
    assert "Manual: deleted" in settings.cleanup_last_summary


def test_auto_sweep_does_nothing_while_disabled(db_session, gh_source, monkeypatch):
    from app.services import scheduler

    _seed_aged_jobs(db_session, gh_source)
    monkeypatch.setattr(scheduler, "session_scope", lambda: _Ctx(db_session))
    scheduler._sweep_old_jobs()
    assert _count(db_session, Job) == 4                    # off by default: nothing deleted
    _enable_cleanup(db_session, 7)
    scheduler._sweep_old_jobs()
    # The sweep uses the real clock, so every fixture job is "old" - only the saved one survives.
    assert sorted(db_session.scalars(select(Job.external_id))) == ["2"]


class _Ctx:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, *exc):
        return False


def test_ingestion_skips_old_jobs_only_when_cleanup_enabled(db_session, gh_source):
    handler, _ = gh_handler([[gh_job(1)]])               # fixture job posted ~24 days before NOW
    run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    assert _count(db_session, Job) == 1                    # cleanup off: saved normally
    db_session.execute(Job.__table__.delete())
    db_session.commit()
    _enable_cleanup(db_session, 7)
    handler, _ = gh_handler([[gh_job(1)]])
    run = run_ingestion(db_session, gh_source, client=mock_client(handler), now=NOW)
    assert _count(db_session, Job) == 0
    assert run.records_skipped == 1


def test_known_detailed_descriptions_never_downloads_from_r2(db_session, hc_source, monkeypatch):
    from app.services import storage
    monkeypatch.setattr(storage, "get_job_description_html", lambda key: (_ for _ in ()).throw(AssertionError("R2 read")))
    common = dict(source_id=hc_source.id, title="Engineer", company_name="Acme", normalized_company_key="acme",
                  normalized_title_key="engineer", normalized_location_key="", first_seen_at=NOW, last_seen_at=NOW)
    db_session.add(Job(external_id="db", application_url="https://hiringcafe.com/job/db", content_hash="a",
                       description="<p>In Postgres</p>", description_text="In Postgres", **common))
    db_session.add(Job(external_id="r2only", application_url="https://hiringcafe.com/job/r2", content_hash="b",
                       description=None, description_html_r2_key="job-descriptions/x.html",
                       description_text="Only in R2", **common))
    db_session.commit()
    known = _known_detailed_descriptions(db_session, hc_source)
    assert known == {"db": {"description": "<p>In Postgres</p>", "description_text": "In Postgres"}}
