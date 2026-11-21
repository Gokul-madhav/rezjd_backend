"""Job description HTML offload to object storage (mocked, no network)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.db.job_models import Job
from app.services import storage
from app.services.jobs.ingestion_service import create_source, purge_old_records, run_ingestion
from tests.jobs_helpers import gh_handler, gh_job, mock_client

NOW = datetime(2026, 10, 24, 12, 0, tzinfo=timezone.utc)


def _source(db_session):
    return create_source(db_session, name="Acme", provider="greenhouse",
                         configuration={"board_token": "acme", "company_name": "Acme"})


def test_description_stored_inline_when_r2_disabled(db_session):
    """Default test environment has no R2 credentials: HTML stays in Postgres."""
    source = _source(db_session)
    handler, _ = gh_handler([[gh_job(1)]])
    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)
    job = db_session.scalar(select(Job).where(Job.external_id == "1"))
    assert job.description
    assert job.description_html_r2_key is None


def test_description_offloaded_to_r2_when_available(db_session, monkeypatch):
    uploaded: dict[str, str] = {}

    def fake_put(job_id, html):
        uploaded[str(job_id)] = html
        return f"job-descriptions/{job_id}.html"

    monkeypatch.setattr(storage, "put_job_description_html", fake_put)
    source = _source(db_session)
    handler, _ = gh_handler([[gh_job(1)]])
    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)
    job = db_session.scalar(select(Job).where(Job.external_id == "1"))
    assert job.description == uploaded[str(job.id)]  # Postgres keeps a copy too
    assert job.description_html_r2_key == f"job-descriptions/{job.id}.html"
    assert uploaded[str(job.id)]  # the HTML was actually handed to storage


def test_old_r2_object_deleted_when_description_changes(db_session, monkeypatch):
    calls = {"put": 0, "deleted": []}

    def fake_put(job_id, html):
        calls["put"] += 1
        return f"job-descriptions/{job_id}/v{calls['put']}.html"

    monkeypatch.setattr(storage, "put_job_description_html", fake_put)
    monkeypatch.setattr(storage, "delete_job_description_html", lambda key: calls["deleted"].append(key))

    source = _source(db_session)
    handler, _ = gh_handler([[gh_job(1, content="<p>Original description.</p>")]])
    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)
    job = db_session.scalar(select(Job).where(Job.external_id == "1"))
    first_key = job.description_html_r2_key
    assert first_key is not None

    handler2, _ = gh_handler([[gh_job(1, content="<p>Completely different description now.</p>")]])
    run_ingestion(db_session, source, client=mock_client(handler2), now=NOW + timedelta(hours=1))
    db_session.refresh(job)
    assert job.description_html_r2_key != first_key
    assert first_key in calls["deleted"]


def test_purge_deletes_r2_object_before_dropping_row(db_session, monkeypatch):
    from app import config

    deleted = []
    monkeypatch.setattr(storage, "delete_job_description_html", lambda key: deleted.append(key))

    source = _source(db_session)
    old_time = NOW - timedelta(days=config.JOB_RETENTION_DAYS + 1)
    job = Job(
        source_id=source.id, external_id="purge-me", title="Old Job", company_name="Acme",
        application_url="https://example.com/jobs/1", content_hash="x",
        normalized_company_key="acme", normalized_title_key="old job",
        first_seen_at=old_time, last_seen_at=old_time, status="expired",
        status_changed_at=old_time, description_html_r2_key="job-descriptions/old.html",
    )
    db_session.add(job)
    db_session.commit()

    result = purge_old_records(db_session, now=NOW)
    assert result["jobs_deleted"] == 1
    assert deleted == ["job-descriptions/old.html"]
    assert db_session.scalar(select(Job).where(Job.external_id == "purge-me")) is None


def test_last_seen_at_not_touched_within_throttle_window(db_session):
    source = _source(db_session)
    handler, _ = gh_handler([[gh_job(1)]])
    run_ingestion(db_session, source, client=mock_client(handler), now=NOW)
    job = db_session.scalar(select(Job).where(Job.external_id == "1"))
    assert job.last_seen_at.replace(tzinfo=timezone.utc) == NOW

    # Default throttle is 6h; a 2h-later run should not rewrite the row.
    run_ingestion(db_session, source, client=mock_client(handler), now=NOW + timedelta(hours=2))
    db_session.refresh(job)
    assert job.last_seen_at.replace(tzinfo=timezone.utc) == NOW


def test_text_to_html_escapes_and_builds_lists():
    from app.services.jobs.normalization import text_to_html
    assert text_to_html(None) is None and text_to_html("   ") is None
    assert text_to_html("Hi <b>\nthere\n\n• one\n2) two") == "<p>Hi &lt;b&gt;<br>there</p><ul><li>one</li><li>two</li></ul>"


def test_listing_without_html_keeps_the_stored_description(db_session, monkeypatch):
    """A repeat scrape that skipped the detail request must not wipe a good description."""
    from app.services.jobs.ingestion_service import _apply_description
    from app.services.jobs.base_connector import NormalizedJob
    deleted = []
    monkeypatch.setattr(storage, "delete_job_description_html", lambda key: deleted.append(key))
    job = Job(description="<p>Keep me</p>", description_text="Keep me", description_html_r2_key="job-descriptions/k.html")

    class Item:  # only the fields _apply_description reads
        description = None
        description_text = "Keep me"

    _apply_description(job, Item())
    assert job.description == "<p>Keep me</p>" and job.description_html_r2_key == "job-descriptions/k.html"
    assert deleted == []

    Item.description_text = None  # the source really dropped the description
    _apply_description(job, Item())
    assert job.description is None and job.description_html_r2_key is None
    assert deleted == ["job-descriptions/k.html"]
