"""Repair script: rebuild lost R2 descriptions, copy R2-only HTML, drop orphans."""
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.db.job_models import Job
from app.scripts import repair_job_descriptions as repair
from app.services import storage
from app.services.jobs.ingestion_service import create_source

NOW = datetime(2026, 11, 21, tzinfo=timezone.utc)


def test_repair_rebuilds_copies_and_deletes_orphans(db_session, monkeypatch):
    source = create_source(db_session, name="Acme", provider="greenhouse",
                           configuration={"board_token": "acme", "company_name": "Acme"})
    common = dict(source_id=source.id, title="Engineer", company_name="Acme", normalized_company_key="acme",
                  normalized_title_key="engineer", normalized_location_key="", content_hash="h",
                  first_seen_at=NOW, last_seen_at=NOW)
    lost = Job(external_id="1", application_url="https://x/1", description=None,
               description_html_r2_key="job-descriptions/lost.html", description_text="Lost role\n\n- Python", **common)
    kept = Job(external_id="2", application_url="https://x/2", description=None,
               description_html_r2_key="job-descriptions/kept.html", description_text="Kept", **common)
    db_session.add_all([lost, kept])
    db_session.commit()

    old = datetime.now(timezone.utc) - timedelta(days=2)
    objects = {"job-descriptions/kept.html": old, "job-descriptions/orphan.html": old,
               "job-descriptions/fresh.html": datetime.now(timezone.utc)}
    deleted = []
    monkeypatch.setattr(storage, "_client", lambda: object())
    monkeypatch.setattr(repair, "_list_objects", lambda client: objects)
    monkeypatch.setattr(storage, "get_job_description_html", lambda key: "<p>Kept</p>" if key.endswith("kept.html") else None)
    monkeypatch.setattr(storage, "delete_job_description_html_many", lambda keys: deleted.extend(keys))

    assert repair.main([]) == 0  # dry run changes nothing
    db_session.expire_all()
    assert db_session.scalar(select(Job).where(Job.external_id == "1")).description is None
    assert deleted == []

    assert repair.main(["--apply", "--workers", "2"]) == 0
    db_session.expire_all()
    lost = db_session.scalar(select(Job).where(Job.external_id == "1"))
    kept = db_session.scalar(select(Job).where(Job.external_id == "2"))
    assert lost.description == "<p>Lost role</p><ul><li>Python</li></ul>" and lost.description_html_r2_key is None
    assert kept.description == "<p>Kept</p>" and kept.description_html_r2_key == "job-descriptions/kept.html"
    assert deleted == ["job-descriptions/orphan.html"]  # fresh objects are left alone
