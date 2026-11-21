"""Connector tests using saved real-provider fixtures and mocked HTTP."""
from __future__ import annotations

import httpx
import pytest

from app.services.jobs.base_connector import (
    ConnectorConfigError,
    ConnectorFetchError,
    InvalidJobRecord,
)
from app.services.jobs.greenhouse_connector import GreenhouseConnector
from app.services.jobs.http_client import ConnectorHTTPError, get_json
from app.services.jobs.lever_connector import PAGE_SIZE, LeverConnector
from app.services.jobs.source_registry import get_connector, supported_providers
from tests.jobs_helpers import gh_job, load_fixture, mock_client

GH = GreenhouseConnector()
LV = LeverConnector()


# ---------------------------------------------------------------------------
# Registry and config validation
# ---------------------------------------------------------------------------
def test_registry_only_exposes_permitted_connectors():
    assert supported_providers() == [
        "ashby", "career_site", "greenhouse", "hiringcafe", "lever", "smartrecruiters",
    ]
    for name in ("linkedin", "indeed", "naukri"):
        with pytest.raises(ConnectorConfigError):
            get_connector(name)


@pytest.mark.parametrize("cfg", [{}, {"board_token": ""}, {"board_token": "../etc"},
                                 {"board_token": "a b"}, {"board_token": "ok", "stale_days": 0},
                                 {"board_token": "ok", "company_website": "javascript:alert(1)"}])
def test_greenhouse_invalid_config(cfg):
    with pytest.raises(ConnectorConfigError):
        GH.validate_config(cfg)


def test_greenhouse_config_is_cleaned():
    cfg = GH.validate_config({"board_token": " GitLab ", "company_name": " GitLab ", "stale_days": "5"})
    assert cfg == {"board_token": "gitlab", "company_name": "GitLab", "stale_days": 5}
    assert GH.endpoint(cfg) == "https://boards-api.greenhouse.io/v1/boards/gitlab/jobs"


@pytest.mark.parametrize("cfg", [{}, {"site": "x y"}, {"site": "ok", "region": "mars"}])
def test_lever_invalid_config(cfg):
    with pytest.raises(ConnectorConfigError):
        LV.validate_config(cfg)


def test_lever_eu_endpoint():
    cfg = LV.validate_config({"site": "acme", "region": "eu"})
    assert LV.endpoint(cfg) == "https://api.eu.lever.co/v0/postings/acme"


# ---------------------------------------------------------------------------
# Greenhouse fetch + normalize (real fixture)
# ---------------------------------------------------------------------------
def test_greenhouse_fixture_normalizes():
    payload = load_fixture("greenhouse_board.json")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["params"] = dict(request.url.params)
        seen["path"] = request.url.path
        return httpx.Response(200, json=payload)

    cfg = GH.validate_config({"board_token": "gitlab", "company_name": "GitLab"})
    raw = GH.fetch_jobs(cfg, client=mock_client(handler))
    assert seen["path"] == "/v1/boards/gitlab/jobs"
    assert seen["params"]["content"] == "true"
    assert len(raw) == 2
    jobs = [GH.normalize_job(r, cfg) for r in raw]
    paid = next(j for j in jobs if j.salary_min is not None)
    assert paid.salary_currency == "USD" and paid.salary_max >= paid.salary_min
    assert paid.salary_period is None  # API does not state the interval
    for job in jobs:
        assert job.company_name == "GitLab"
        assert job.application_url.startswith("https://")
        assert job.posted_at is not None and job.posted_at.tzinfo is not None
        assert "<script" not in (job.description or "")
        assert job.description_text and "&lt;" not in job.description_text
        assert len(job.content_hash) == 64
        assert job.normalized_company_key == "gitlab"


def test_greenhouse_empty_board():
    client = mock_client(lambda r: httpx.Response(200, json={"jobs": [], "meta": {"total": 0}}))
    assert GH.fetch_jobs(GH.validate_config({"board_token": "acme"}), client=client) == []


def test_greenhouse_unexpected_format():
    client = mock_client(lambda r: httpx.Response(200, json={"unexpected": True}))
    with pytest.raises(ConnectorFetchError):
        GH.fetch_jobs(GH.validate_config({"board_token": "acme"}), client=client)


def test_greenhouse_404_is_config_problem():
    client = mock_client(lambda r: httpx.Response(404, json={}))
    with pytest.raises(ConnectorFetchError, match="board_token"):
        GH.fetch_jobs(GH.validate_config({"board_token": "missing"}), client=client)


def test_greenhouse_missing_optional_fields():
    cfg = GH.validate_config({"board_token": "acme"})
    job = GH.normalize_job({"id": 1, "title": "Engineer",
                            "absolute_url": "https://boards.greenhouse.io/acme/jobs/1"}, cfg)
    assert job.location is None and job.city is None and job.country is None
    assert job.workplace_type == "unknown"
    assert job.salary_min is None and job.salary_currency is None
    assert job.description is None
    assert job.company_name == "acme"


@pytest.mark.parametrize("raw", [
    {"title": "No id", "absolute_url": "https://x.io/1"},
    {"id": 2, "title": "", "absolute_url": "https://x.io/2"},
    {"id": 3, "title": "Bad URL", "absolute_url": "javascript:alert(1)"},
    {"id": 4, "title": "Bad URL", "absolute_url": "ftp://x.io/4"},
])
def test_greenhouse_invalid_records_are_skipped(raw):
    with pytest.raises(InvalidJobRecord):
        GH.normalize_job(raw, GH.validate_config({"board_token": "acme"}))


def test_greenhouse_metadata_employment_and_workplace():
    cfg = GH.validate_config({"board_token": "acme"})
    raw = gh_job(5, location="Bengaluru, India", metadata=[
        {"name": "Employment Type", "value": "Full-time"},
        {"name": "Workplace Type", "value": "Hybrid"},
    ])
    job = GH.normalize_job(raw, cfg)
    assert job.employment_type == "full_time" and job.employment_type_raw == "Full-time"
    assert job.workplace_type == "hybrid"
    assert (job.city, job.country) == ("Bengaluru", "India")
    assert job.experience_min_years == 3
    assert {"Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"} <= set(job.required_skills)


# ---------------------------------------------------------------------------
# Lever fetch + normalize (real fixture, pagination)
# ---------------------------------------------------------------------------
def test_lever_fixture_normalizes():
    payload = load_fixture("lever_postings.json")
    cfg = LV.validate_config({"site": "palantir", "company_name": "Palantir"})
    raw = LV.fetch_jobs(cfg, client=mock_client(lambda r: httpx.Response(200, json=payload)))
    jobs = [LV.normalize_job(r, cfg) for r in raw]
    assert len(jobs) == 2
    for job in jobs:
        assert job.company_name == "Palantir"
        assert job.external_id and job.application_url.startswith("https://jobs.lever.co/")
        assert job.workplace_type in ("remote", "hybrid", "onsite", "unknown")
        assert job.posted_at.tzinfo is not None


def test_lever_pagination_stops_on_short_page():
    pages = []

    def handler(request: httpx.Request) -> httpx.Response:
        skip = int(request.url.params["skip"])
        pages.append(skip)
        count = PAGE_SIZE if skip < PAGE_SIZE * 2 else 7
        return httpx.Response(200, json=[
            {"id": f"id-{skip + i}", "text": "Engineer", "hostedUrl": f"https://jobs.lever.co/a/{skip + i}"}
            for i in range(count)
        ])

    raw = LV.fetch_jobs(LV.validate_config({"site": "acme"}), client=mock_client(handler))
    assert pages == [0, PAGE_SIZE, PAGE_SIZE * 2]
    assert len(raw) == PAGE_SIZE * 2 + 7


def test_lever_structured_salary_and_country():
    cfg = LV.validate_config({"site": "acme", "company_name": "Acme"})
    job = LV.normalize_job({
        "id": "abc", "text": "Senior Data Engineer", "hostedUrl": "https://jobs.lever.co/acme/abc",
        "categories": {"commitment": "Contract", "location": "Toronto"},
        "country": "CA", "workplaceType": "remote", "createdAt": 1760000000000,
        "salaryRange": {"min": 100000, "max": 90000, "currency": "cad", "interval": "per-year-salary"},
    }, cfg)
    assert job.employment_type == "contract"
    assert job.workplace_type == "remote"
    assert job.country == "Canada"
    assert (job.salary_min, job.salary_max) == (90000, 100000)  # swapped into order
    assert job.salary_currency == "CAD" and job.salary_period == "year"
    assert job.seniority_level == "senior"


def test_lever_unexpected_format():
    client = mock_client(lambda r: httpx.Response(200, json={"error": "nope"}))
    with pytest.raises(ConnectorFetchError):
        LV.fetch_jobs(LV.validate_config({"site": "acme"}), client=client)


# ---------------------------------------------------------------------------
# HTTP client: retries, rate limits, timeouts
# ---------------------------------------------------------------------------
def test_http_retries_5xx_then_succeeds():
    calls = {"n": 0}
    sleeps = []

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, json={"ok": True})

    assert get_json("https://x.io/a", client=mock_client(handler), max_retries=3,
                    sleep=sleeps.append) == {"ok": True}
    assert calls["n"] == 3 and sleeps == [1, 2]


def test_http_honours_retry_after_on_429():
    calls = {"n": 0}
    sleeps = []

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json=[])

    get_json("https://x.io/a", client=mock_client(handler), max_retries=2, sleep=sleeps.append)
    assert sleeps == [7.0]


def test_http_gives_up_after_bounded_retries():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(500)

    with pytest.raises(ConnectorHTTPError, match="HTTP 500"):
        get_json("https://x.io/a", client=mock_client(handler), max_retries=2, sleep=lambda s: None)
    assert calls["n"] == 3


def test_http_does_not_retry_4xx():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(403)

    with pytest.raises(ConnectorHTTPError) as info:
        get_json("https://x.io/a", client=mock_client(handler), max_retries=3, sleep=lambda s: None)
    assert info.value.status_code == 403 and calls["n"] == 1


def test_http_timeout_is_retried_then_reported():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ConnectorHTTPError, match="ReadTimeout"):
        get_json("https://x.io/a", client=mock_client(handler), max_retries=1, sleep=lambda s: None)


def test_http_rejects_non_http_urls():
    with pytest.raises(ConnectorHTTPError):
        get_json("file:///etc/passwd")


def test_http_invalid_json():
    client = mock_client(lambda r: httpx.Response(200, content=b"<html>"))
    with pytest.raises(ConnectorHTTPError, match="JSON"):
        get_json("https://x.io/a", client=client, max_retries=0)
