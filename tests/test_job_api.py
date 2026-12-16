"""Job Intelligence API: auth, ownership, search, saved jobs, prefs, admin."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import select

from app.db.job_models import Job, JobMatch, Notification, SavedJob
from app.services.jobs.ingestion_service import create_source, run_ingestion
from tests.jobs_helpers import gh_job, mock_client

NOW = datetime.now(timezone.utc)
API = "/api/v1"


def _post_ago(days: int) -> str:
    return (NOW - timedelta(days=days)).isoformat()


@pytest.fixture()
def seeded(db_session):
    source = create_source(db_session, name="Acme", provider="greenhouse",
                           configuration={"board_token": "acme", "company_name": "Acme"})
    jobs = [
        gh_job(1, title="Senior Backend Engineer", location="Remote, India", first_published=_post_ago(1),
               metadata=[{"name": "Employment Type", "value": "Full-time"}],
               pay_input_ranges=[{"min_cents": 9_000_000, "max_cents": 12_000_000, "currency_type": "USD"}]),
        gh_job(2, title="Frontend Engineer", location="Berlin, Germany", first_published=_post_ago(10),
               content="&lt;p&gt;React, TypeScript and CSS. 2+ years of experience required.&lt;/p&gt;" * 10),
        gh_job(3, title="Data Scientist", location="London, UK", first_published=_post_ago(40),
               content="&lt;p&gt;Python, Pandas, Machine Learning and Statistics.&lt;/p&gt;" * 10,
               metadata=[{"name": "Employment Type", "value": "Contract"}]),
    ]
    client = mock_client(lambda r: httpx.Response(200, json={"jobs": jobs}))
    run_ingestion(db_session, source, client=client)
    expired = Job(source_id=source.id, external_id="old", title="Old Role", company_name="Acme",
                  application_url="https://boards.greenhouse.io/acme/jobs/old", content_hash="x",
                  normalized_company_key="acme", normalized_title_key="old role", status="expired")
    db_session.add(expired)
    db_session.commit()
    return {j.external_id: j for j in db_session.scalars(select(Job))}


@pytest.fixture()
def user_client(client, auth_as, sql_engine):
    auth_as("job-user-1", "jobs@example.com")
    return client


def _profile(client):
    client.put(f"{API}/profile/me", json={"professional_title": "Backend Engineer", "years_of_experience": 4})
    for name in ("Python", "FastAPI", "PostgreSQL"):
        client.post(f"{API}/profile/me/skills", json={"name": name})


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method,path", [
    ("get", "/jobs"), ("get", "/jobs/recommended"), ("get", "/saved-jobs"),
    ("post", "/saved-jobs"), ("get", "/job-preferences/me"), ("put", "/job-preferences/me"),
    ("get", "/notifications"), ("get", "/admin/job-sources"), ("get", "/admin/job-ingestion-runs"),
])
def test_endpoints_require_auth(client, sql_engine, method, path):
    response = getattr(client, method)(f"{API}{path}", **({"json": {}} if method in ("post", "put") else {}))
    assert response.status_code in (401, 403)


def test_admin_endpoints_forbid_normal_users(user_client, seeded):
    assert user_client.get(f"{API}/admin/job-sources").status_code == 403
    assert user_client.get(f"{API}/admin/job-ingestion-runs").status_code == 403
    assert user_client.post(f"{API}/admin/job-sources", json={"name": "x", "provider": "lever",
                                                               "configuration": {"site": "x"}}).status_code == 403
    source_id = seeded["1"].source_id
    assert user_client.post(f"{API}/admin/job-sources/{source_id}/ingest").status_code == 403


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def test_search_lists_only_active_jobs_without_full_description(user_client, seeded):
    body = user_client.get(f"{API}/jobs").json()
    titles = {i["title"] for i in body["items"]}
    assert "Old Role" not in titles and len(titles) == 3
    item = body["items"][0]
    assert "description" not in item and len(item["snippet"] or "") <= 281
    assert body["pagination"] == {"total": 3, "limit": 20, "offset": 0, "has_more": False}


@pytest.mark.parametrize("params,expected", [
    ({"q": "backend"}, {"Senior Backend Engineer"}),
    ({"workplace": "remote"}, {"Senior Backend Engineer"}),
    ({"employment": "contract"}, {"Data Scientist"}),
    ({"country": "germany"}, {"Frontend Engineer"}),
    ({"location": "london"}, {"Data Scientist"}),
    ({"seniority": "senior"}, {"Senior Backend Engineer"}),
    ({"salary_min": 100000}, {"Senior Backend Engineer"}),
    ({"skills": "React"}, {"Frontend Engineer"}),
    ({"posted_within_days": 5}, {"Senior Backend Engineer"}),
    ({"company": "acme", "title": "scientist"}, {"Data Scientist"}),
])
def test_search_filters(user_client, seeded, params, expected):
    body = user_client.get(f"{API}/jobs", params=params).json()
    assert {i["title"] for i in body["items"]} == expected


def test_search_sort_and_pagination(user_client, seeded):
    recent = user_client.get(f"{API}/jobs", params={"sort": "recent", "limit": 2}).json()
    assert [i["title"] for i in recent["items"]] == ["Senior Backend Engineer", "Frontend Engineer"]
    assert recent["pagination"]["has_more"] is True
    page2 = user_client.get(f"{API}/jobs", params={"sort": "recent", "limit": 2, "offset": 2}).json()
    assert [i["title"] for i in page2["items"]] == ["Data Scientist"]
    salary = user_client.get(f"{API}/jobs", params={"sort": "salary"}).json()
    assert salary["items"][0]["salary_max"] == 120000


def test_search_sort_by_match(user_client, seeded):
    _profile(user_client)
    body = user_client.get(f"{API}/jobs", params={"sort": "match"}).json()
    scores = [i["match"]["score"] for i in body["items"]]
    assert scores == sorted(scores, reverse=True)
    assert body["items"][0]["title"] == "Senior Backend Engineer"
    filtered = user_client.get(f"{API}/jobs", params={"min_match": scores[0]}).json()
    assert all(i["match"]["score"] >= scores[0] for i in filtered["items"])


@pytest.mark.parametrize("params", [
    {"sort": "price; DROP TABLE jobs"}, {"limit": 500}, {"limit": 0}, {"offset": -1},
    {"workplace": "space"}, {"employment": "slave"}, {"min_match": 101},
    {"q": "x" * 201}, {"salary_min": 10, "salary_max": 5}, {"posted_within_days": 0},
])
def test_search_rejects_invalid_params(user_client, seeded, params):
    assert user_client.get(f"{API}/jobs", params=params).status_code == 422


def test_search_like_wildcards_are_escaped(user_client, seeded):
    assert user_client.get(f"{API}/jobs", params={"q": "%"}).json()["items"] == []


# ---------------------------------------------------------------------------
# Detail & match
# ---------------------------------------------------------------------------
def test_job_detail_and_match_breakdown(user_client, seeded):
    _profile(user_client)
    job = seeded["1"]
    detail = user_client.get(f"{API}/jobs/{job.id}").json()
    assert detail["description"] and "<script" not in detail["description"]
    assert detail["application_url"] == "https://boards.greenhouse.io/acme/jobs/1"
    assert detail["match"]["score"] > 0
    match = user_client.get(f"{API}/jobs/{job.id}/match").json()
    assert set(match["matched_skills"]) >= {"Python", "FastAPI", "PostgreSQL"}
    assert len(match["dimensions"]) == 6
    assert "not a hiring probability" in match["disclaimer"]
    assert match["algorithm_version"] == "v2"


def test_expired_job_detail_is_still_viewable_and_flagged(user_client, seeded):
    detail = user_client.get(f"{API}/jobs/{seeded['old'].id}").json()
    assert detail["status"] == "expired"


def test_missing_job_returns_404(user_client, seeded):
    import uuid

    missing = uuid.uuid4()
    assert user_client.get(f"{API}/jobs/{missing}").status_code == 404
    assert user_client.get(f"{API}/jobs/{missing}/match").status_code == 404
    assert user_client.get(f"{API}/jobs/not-a-uuid").status_code == 422


def test_match_scores_are_persisted_and_refreshed_on_profile_change(user_client, seeded, db_session):
    job = seeded["1"]
    first = user_client.get(f"{API}/jobs/{job.id}/match").json()
    _profile(user_client)
    second = user_client.get(f"{API}/jobs/{job.id}/match").json()
    assert second["score"] != first["score"]
    rows = list(db_session.scalars(select(JobMatch).where(JobMatch.job_id == job.id)))
    assert len(rows) == 1  # refreshed in place, not duplicated


def test_bounded_match_profile(user_client, seeded):
    ids = [str(seeded[k].id) for k in ("1", "2")]
    body = user_client.post(f"{API}/jobs/match-profile", json={"job_ids": ids}).json()
    assert len(body) == 2
    too_many = {"job_ids": [str(seeded["1"].id)] * 51}
    assert user_client.post(f"{API}/jobs/match-profile", json=too_many).status_code == 422


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------
def test_recommendations_for_incomplete_profile_still_return_jobs(user_client, seeded):
    body = user_client.get(f"{API}/jobs/recommended").json()
    assert len(body["items"]) == 3
    assert body["profile_completeness"]["profile_is_empty"] is True
    assert body["profile_completeness"]["tips"]


def test_recommendations_rank_relevant_jobs_and_explain(user_client, seeded):
    _profile(user_client)
    user_client.put(f"{API}/job-preferences/me", json={"preferred_workplace_types": ["remote"]})
    body = user_client.get(f"{API}/jobs/recommended").json()
    top = body["items"][0]
    assert top["title"] == "Senior Backend Engineer"
    assert top["match"]["reason"] and "skills" in top["match"]["reason"]
    assert all(i["status"] == "active" for i in body["items"])


def test_recommendations_respect_exclusions_and_employment(user_client, seeded):
    user_client.put(f"{API}/job-preferences/me", json={"excluded_companies": ["ACME Inc"]})
    assert user_client.get(f"{API}/jobs/recommended").json()["items"] == []
    user_client.put(f"{API}/job-preferences/me", json={"excluded_companies": [],
                                                       "preferred_employment_types": ["contract"]})
    titles = {i["title"] for i in user_client.get(f"{API}/jobs/recommended").json()["items"]}
    assert "Data Scientist" in titles and "Senior Backend Engineer" not in titles


# ---------------------------------------------------------------------------
# Saved jobs
# ---------------------------------------------------------------------------
def test_saved_jobs_crud_and_duplicate_prevention(user_client, seeded):
    job_id = str(seeded["1"].id)
    created = user_client.post(f"{API}/saved-jobs", json={"job_id": job_id, "notes": "  apply soon "})
    assert created.status_code == 201 and created.json()["notes"] == "apply soon"
    again = user_client.post(f"{API}/saved-jobs", json={"job_id": job_id})
    assert again.status_code == 200
    listing = user_client.get(f"{API}/saved-jobs").json()
    assert listing["pagination"]["total"] == 1 and listing["items"][0]["notes"] == "apply soon"
    assert user_client.get(f"{API}/jobs/{job_id}").json()["is_saved"] is True
    assert user_client.patch(f"{API}/saved-jobs/{job_id}", json={"notes": "done"}).json()["notes"] == "done"
    assert user_client.get(f"{API}/jobs", params={"saved": "true"}).json()["pagination"]["total"] == 1
    assert user_client.delete(f"{API}/saved-jobs/{job_id}").status_code == 204
    assert user_client.delete(f"{API}/saved-jobs/{job_id}").status_code == 404
    assert user_client.get(f"{API}/saved-jobs").json()["items"] == []


def test_saved_expired_jobs_are_listed_and_flagged(user_client, seeded):
    user_client.post(f"{API}/saved-jobs", json={"job_id": str(seeded["old"].id)})
    items = user_client.get(f"{API}/saved-jobs").json()["items"]
    assert items[0]["job"]["status"] == "expired"
    assert user_client.get(f"{API}/saved-jobs", params={"include_inactive": "false"}).json()["items"] == []


def test_saved_jobs_are_isolated_between_users(client, auth_as, sql_engine, seeded):
    job_id = str(seeded["1"].id)
    auth_as("user-a", "a@example.com")
    client.post(f"{API}/saved-jobs", json={"job_id": job_id, "notes": "private"})
    auth_as("user-b", "b@example.com")
    assert client.get(f"{API}/saved-jobs").json()["items"] == []
    assert client.get(f"{API}/jobs/{job_id}").json()["is_saved"] is False
    assert client.patch(f"{API}/saved-jobs/{job_id}", json={"notes": "hack"}).status_code == 404
    assert client.delete(f"{API}/saved-jobs/{job_id}").status_code == 404
    auth_as("user-a", "a@example.com")
    assert client.get(f"{API}/saved-jobs").json()["items"][0]["notes"] == "private"


def test_save_missing_job(user_client, seeded):
    import uuid

    assert user_client.post(f"{API}/saved-jobs", json={"job_id": str(uuid.uuid4())}).status_code == 404


# ---------------------------------------------------------------------------
# Preferences
# ---------------------------------------------------------------------------
def test_preferences_default_partial_and_validation(user_client, sql_engine):
    assert user_client.get(f"{API}/job-preferences/me").json()["target_roles"] == []
    saved = user_client.put(f"{API}/job-preferences/me", json={
        "target_roles": ["Backend Engineer", "backend engineer", " "],
        "preferred_workplace_types": ["remote", "remote", "hybrid"],
        "salary_currency": "usd", "minimum_salary": 100000,
    }).json()
    assert saved["target_roles"] == ["Backend Engineer"]
    assert saved["preferred_workplace_types"] == ["remote", "hybrid"]
    assert saved["salary_currency"] == "USD"
    partial = user_client.put(f"{API}/job-preferences/me", json={"alerts_enabled": True}).json()
    assert partial["target_roles"] == ["Backend Engineer"] and partial["alerts_enabled"] is True
    assert user_client.put(f"{API}/job-preferences/me", json={}).status_code == 200
    for bad in ({"preferred_workplace_types": ["moon"]}, {"minimum_salary": -1},
                {"salary_currency": "dollars"}, {"experience_level": "god"}, {"alert_min_score": 101}):
        assert user_client.put(f"{API}/job-preferences/me", json=bad).status_code == 422


def test_preferences_are_per_user(client, auth_as, sql_engine):
    auth_as("pa", "pa@example.com")
    client.put(f"{API}/job-preferences/me", json={"target_roles": ["Designer"]})
    auth_as("pb", "pb@example.com")
    assert client.get(f"{API}/job-preferences/me").json()["target_roles"] == []


# ---------------------------------------------------------------------------
# Alerts / notifications
# ---------------------------------------------------------------------------
def test_new_strong_matches_create_in_app_notifications(client, auth_as, sql_engine, db_session):
    auth_as("alert-user", "alert@example.com")
    _profile(client)
    client.put(f"{API}/job-preferences/me", json={"alerts_enabled": True, "alert_min_score": 50,
                                                  "preferred_workplace_types": ["remote"]})
    source = create_source(db_session, name="New", provider="greenhouse", configuration={"board_token": "new"})
    jobs = [gh_job(10, title="Backend Engineer", location="Remote, India"),
            gh_job(11, title="Chef", location="Paris", content="&lt;p&gt;Cook food.&lt;/p&gt;")]
    run_ingestion(db_session, source, client=mock_client(lambda r: httpx.Response(200, json={"jobs": jobs})))
    notes = client.get(f"{API}/notifications").json()
    assert notes["unread_count"] == 1
    assert "Backend Engineer" in notes["items"][0]["title"]
    # Re-ingesting does not duplicate the alert.
    run_ingestion(db_session, source, client=mock_client(lambda r: httpx.Response(200, json={"jobs": jobs})))
    assert db_session.query(Notification).count() == 1
    note_id = notes["items"][0]["id"]
    assert client.post(f"{API}/notifications/{note_id}/read").json()["read_at"]
    assert client.get(f"{API}/notifications").json()["unread_count"] == 0
    auth_as("other", "other@example.com")
    assert client.post(f"{API}/notifications/{note_id}/read").status_code == 404


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------
@pytest.fixture()
def admin_client(client, auth_as, sql_engine):
    auth_as("admin-1", "admin@example.com", admin=True)
    return client


def test_admin_source_management(admin_client, monkeypatch):
    bad = admin_client.post(f"{API}/admin/job-sources", json={"name": "x", "provider": "linkedin"})
    assert bad.status_code == 422
    bad_cfg = admin_client.post(f"{API}/admin/job-sources", json={"name": "x", "provider": "greenhouse",
                                                                  "configuration": {}})
    assert bad_cfg.status_code == 422
    created = admin_client.post(f"{API}/admin/job-sources", json={
        "name": "GitLab", "provider": "greenhouse", "configuration": {"board_token": "gitlab"}})
    assert created.status_code == 201
    body = created.json()
    assert body["base_url"] == "https://boards-api.greenhouse.io/v1/boards/gitlab/jobs"
    assert body["stale_days"] == 3
    dup = admin_client.post(f"{API}/admin/job-sources", json={
        "name": "GitLab", "provider": "greenhouse", "configuration": {"board_token": "gitlab"}})
    assert dup.status_code == 409
    patched = admin_client.patch(f"{API}/admin/job-sources/{body['id']}", json={"is_enabled": False})
    assert patched.json()["is_enabled"] is False
    assert len(admin_client.get(f"{API}/admin/job-sources").json()) == 1

    disabled = admin_client.post(f"{API}/admin/job-sources/{body['id']}/ingest")
    assert disabled.status_code == 409  # API ingestion disabled by default
    monkeypatch.setattr("app.config.JOB_INGESTION_ENABLED", True)
    assert admin_client.post(f"{API}/admin/job-sources/{body['id']}/ingest").status_code == 409  # source off


def test_admin_trigger_queues_a_run_for_the_scraper_engine(admin_client, monkeypatch, db_session):
    from app.services import scheduler

    monkeypatch.setattr("app.config.JOB_INGESTION_ENABLED", True)
    source = create_source(db_session, name="Acme", provider="greenhouse", configuration={"board_token": "acme"})
    admin_client.patch(f"{API}/admin/scheduler", json={"enabled": True})
    offline = admin_client.post(f"{API}/admin/job-sources/{source.id}/ingest")
    assert offline.status_code == 409 and "engine is not running" in offline.json()["detail"]

    assert scheduler.claim_lease(db_session)  # an engine is up
    response = admin_client.post(f"{API}/admin/job-sources/{source.id}/ingest")
    assert response.status_code == 202 and response.json()["status"] == "running"
    assert response.json()["control"] == "queued" and response.json()["failure_class"] is None
    again = admin_client.post(f"{API}/admin/job-sources/{source.id}/ingest")
    assert again.status_code == 409  # run already in progress
    runs = admin_client.get(f"{API}/admin/job-ingestion-runs").json()
    assert runs[0]["source_name"] == "Acme"
    health = admin_client.get(f"{API}/admin/job-health").json()
    assert health["api_ingestion_enabled"] is True


def test_recommendations_find_relevant_jobs_outside_the_newest_window(user_client, seeded, db_session, monkeypatch):
    """A relevant job must be scored even when many newer, unrelated jobs exist."""
    from app import config as app_config
    from app.services.jobs import recommendation_service

    monkeypatch.setattr(app_config, "JOB_RECOMMEND_CANDIDATES", 20)
    monkeypatch.setattr(recommendation_service, "_DISCOVERY_CANDIDATES", 5)
    source_id = seeded["1"].source_id
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    for i in range(30):  # 30 newer, unrelated jobs - more than the candidate limit
        db_session.add(Job(source_id=source_id, external_id=f"noise{i}", title=f"Store Manager {i}",
                           company_name=f"Shop {i}", application_url=f"https://shop.example/{i}",
                           content_hash=f"n{i}", normalized_company_key=f"shop {i}",
                           normalized_title_key=f"store manager {i}", status="active",
                           posted_at=now - timedelta(minutes=i)))
    db_session.commit()

    _profile(user_client)
    titles = [i["title"] for i in user_client.get(f"{API}/jobs/recommended?limit=50").json()["items"]]
    assert titles[0] == "Senior Backend Engineer"
    assert all(not t.startswith("Store Manager") for t in titles[:1])


def test_job_detail_rebuilds_description_when_r2_copy_is_lost(user_client, seeded, db_session, monkeypatch):
    """A job whose HTML only lived in R2 (now missing) shows its plain text instead of nothing."""
    from app.services import storage
    job = seeded["1"]
    job.description = None
    job.description_html_r2_key = "job-descriptions/lost.html"
    job.description_text = "About the role\n\n- Build APIs\n- Ship <fast>"
    db_session.commit()
    monkeypatch.setattr(storage, "get_job_description_html", lambda key: None)
    html = user_client.get(f"{API}/jobs/{job.id}").json()["description"]
    assert html == "<p>About the role</p><ul><li>Build APIs</li><li>Ship &lt;fast&gt;</li></ul>"
