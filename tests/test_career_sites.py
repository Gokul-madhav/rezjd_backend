"""Company career-website collection: safety, robots.txt, ATS detection, JSON-LD."""
from __future__ import annotations

import json

import httpx
import pytest

from app.services.jobs import safe_fetch
from app.services.jobs.base_connector import ConnectorConfigError, ConnectorFetchError
from app.services.jobs.career_site_connector import (
    CareerSiteConnector,
    collect_career_site,
    detect_ats,
    extract_job_links,
    extract_job_postings,
    normalize_posting,
)
from app.services.jobs.safe_fetch import (
    FetchBlocked,
    PoliteCrawler,
    UnsafeURL,
    fetch,
    is_blocked_domain,
    validate_public_url,
)
from tests.jobs_helpers import mock_client

CS = CareerSiteConnector()


@pytest.fixture(autouse=True)
def fake_dns(monkeypatch):
    """Public IP for every host unless a test overrides it (no real DNS)."""
    table = {"internal.example.com": ["10.0.0.5"], "meta.example.com": ["169.254.169.254"],
             "v6local.example.com": ["::1"]}
    monkeypatch.setattr(safe_fetch, "resolver", lambda host: table.get(host, ["93.184.216.34"]))
    monkeypatch.setattr("app.config.CAREER_CRAWL_DELAY_SECONDS", 0.0)
    monkeypatch.setattr("app.config.JOB_INGESTION_MAX_RETRIES", 0)


def posting(title="Backend Engineer", url="https://acme.example.com/careers/jobs/123", **extra):
    data = {
        "@context": "https://schema.org", "@type": "JobPosting", "title": title, "url": url,
        "description": "<p>We use Python and PostgreSQL. 3+ years of experience required.</p>",
        "datePosted": "2026-10-01", "employmentType": "FULL_TIME",
        "hiringOrganization": {"@type": "Organization", "name": "Acme"},
        "jobLocation": {"@type": "Place", "address": {"addressLocality": "Bengaluru", "addressCountry": "IN"}},
    }
    data.update(extra)
    return data


def ld(*items) -> str:
    return "".join(f'<script type="application/ld+json">{json.dumps(i)}</script>' for i in items)


def site(pages: dict[str, tuple[int, str]], robots: str = "User-agent: *\nAllow: /"):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text=robots)
        status, body = pages.get(url, (404, "not found"))
        return httpx.Response(status, text=body, headers={"Content-Type": "text/html; charset=utf-8"})

    return handler, calls


# ---------------------------------------------------------------------------
# Restricted job boards are never fetched
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("url", [
    "https://www.linkedin.com/jobs/view/123", "https://in.linkedin.com/company/x/jobs",
    "https://www.indeed.com/jobs?q=python", "https://in.indeed.com/viewjob?jk=1", "https://de.indeed.com/",
    "https://www.naukri.com/python-jobs", "https://www.glassdoor.co.in/Job/", "https://www.foundit.in/",
    "https://www.monsterindia.com/", "https://wellfound.com/jobs",
])
def test_restricted_job_boards_are_rejected(url):
    assert is_blocked_domain(url)
    with pytest.raises(UnsafeURL, match="does not permit automated collection"):
        validate_public_url(url)
    with pytest.raises(ConnectorConfigError):
        CS.validate_config({"career_url": url, "company_name": "X"})


def test_similar_names_are_not_blocked():
    assert is_blocked_domain("https://careers.acme.com/jobs") is None
    assert is_blocked_domain("https://www.notlinkedin-careers.com/") is None


# ---------------------------------------------------------------------------
# SSRF protection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("url", [
    "http://localhost/careers", "http://127.0.0.1/", "http://internal.example.com/jobs",
    "http://meta.example.com/latest/meta-data", "http://v6local.example.com/",
    "ftp://acme.example.com/", "file:///etc/passwd", "https://user:pw@acme.example.com/",
    "https://acme.example.com:8080/careers", "https://printer.local/",
])
def test_private_and_unsafe_urls_rejected(url):
    with pytest.raises(UnsafeURL):
        validate_public_url(url)


def test_redirect_to_private_address_is_blocked():
    def handler(request):
        if request.url.host == "acme.example.com":
            return httpx.Response(302, headers={"Location": "http://internal.example.com/admin"})
        return httpx.Response(200, text="secret")

    with pytest.raises(UnsafeURL):
        fetch("https://acme.example.com/careers", client=mock_client(handler))


@pytest.mark.parametrize("status,match", [(403, "refused"), (401, "refused"), (429, "rate-limiting")])
def test_blocking_responses_stop_collection(status, match):
    with pytest.raises(FetchBlocked, match=match):
        fetch("https://acme.example.com/careers", client=mock_client(lambda r: httpx.Response(status)))


def test_captcha_pages_are_not_bypassed():
    body = '<html><div class="g-recaptcha"></div>Verify you are human</html>'
    client = mock_client(lambda r: httpx.Response(200, text=body, headers={"Content-Type": "text/html"}))
    with pytest.raises(FetchBlocked, match="CAPTCHA"):
        fetch("https://acme.example.com/careers", client=client)


# ---------------------------------------------------------------------------
# robots.txt
# ---------------------------------------------------------------------------
def test_robots_disallow_is_honoured():
    handler, calls = site({"https://acme.example.com/careers": (200, ld(posting()))},
                          robots="User-agent: *\nDisallow: /careers")
    crawler = PoliteCrawler(client=mock_client(handler), min_delay=0)
    with pytest.raises(FetchBlocked, match="robots.txt"):
        crawler.get("https://acme.example.com/careers")
    assert calls == ["https://acme.example.com/robots.txt"]


def test_robots_crawl_delay_is_applied():
    pages = {f"https://acme.example.com/careers/jobs/{i}": (200, "<p>x</p>") for i in range(3)}
    handler, _ = site(pages, robots="User-agent: *\nCrawl-delay: 4\nAllow: /")
    sleeps = []
    crawler = PoliteCrawler(client=mock_client(handler), min_delay=0, sleep=sleeps.append)
    for i in range(3):
        crawler.get(f"https://acme.example.com/careers/jobs/{i}")
    assert len(sleeps) == 2 and all(3.5 < s <= 4 for s in sleeps)


def test_missing_robots_allows_collection():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, text="ok", headers={"Content-Type": "text/html"})

    crawler = PoliteCrawler(client=mock_client(handler), min_delay=0)
    assert crawler.get("https://acme.example.com/careers").text == "ok"


# ---------------------------------------------------------------------------
# ATS detection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("https://boards.greenhouse.io/acme", ("greenhouse", "acme")),
    ("https://job-boards.greenhouse.io/razorpay/jobs/1", ("greenhouse", "razorpay")),
    ('<script src="https://boards.greenhouse.io/embed/job_board/js?for=acmeco"></script>', ("greenhouse", "acmeco")),
    ("https://jobs.lever.co/palantir/abc", ("lever", "palantir")),
    ("https://jobs.ashbyhq.com/notion", ("ashby", "notion")),
    ("https://careers.smartrecruiters.com/Freshworks", ("smartrecruiters", "Freshworks")),
    ("https://acme.example.com/careers", None),
])
def test_detect_ats(text, expected):
    assert detect_ats(text if text.startswith("http") else "https://acme.example.com", text) == expected


def test_embedded_greenhouse_board_uses_official_api():
    page = '<html><a href="https://boards.greenhouse.io/acme/jobs/1">Jobs</a></html>'

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if request.url.host == "boards-api.greenhouse.io":
            return httpx.Response(200, json={"jobs": [{
                "id": 1, "title": "Data Engineer", "absolute_url": "https://boards.greenhouse.io/acme/jobs/1",
                "location": {"name": "Remote, India"}}]})
        return httpx.Response(200, text=page, headers={"Content-Type": "text/html"})

    cfg = CS.validate_config({"career_url": "https://acme.example.com/careers", "company_name": "Acme"})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert result["strategy"] == "ats:greenhouse"
    assert [j.title for j in result["jobs"]] == ["Data Engineer"]
    assert result["jobs"][0].company_name == "Acme"


def test_ashby_detection_from_url_skips_company_site():
    calls = []

    def handler(request):
        calls.append(request.url.host)
        return httpx.Response(200, json={"jobs": [{
            "id": "a1", "title": "Designer", "jobUrl": "https://jobs.ashbyhq.com/acme/a1",
            "location": "Berlin", "isRemote": True, "employmentType": "FullTime",
            "descriptionHtml": "<p>Figma</p>", "publishedAt": "2026-10-01T00:00:00Z"}]})

    cfg = CS.validate_config({"career_url": "https://jobs.ashbyhq.com/acme", "company_name": "Acme"})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert result["strategy"] == "ats:ashby"
    job = result["jobs"][0]
    assert job.workplace_type == "remote" and job.employment_type == "full_time"
    assert calls == ["api.ashbyhq.com"]


def test_smartrecruiters_pagination():
    def handler(request):
        offset = int(request.url.params["offset"])
        count = 100 if offset == 0 else 3
        return httpx.Response(200, json={"totalFound": 103, "content": [
            {"id": f"p{offset + i}", "name": "Engineer", "location": {"city": "Pune", "country": "in"},
             "typeOfEmployment": {"label": "Full-time"}} for i in range(count)]})

    cfg = CS.validate_config({"career_url": "https://careers.smartrecruiters.com/Acme", "company_name": "Acme"})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert len(result["jobs"]) == 103
    assert result["jobs"][0].country == "India"


# ---------------------------------------------------------------------------
# schema.org JobPosting
# ---------------------------------------------------------------------------
def test_extract_postings_from_graph_lists_and_bad_blocks():
    html = (
        '<script type="application/ld+json">{bad json</script>'
        + ld({"@graph": [{"@type": "Organization"}, posting("A")]})
        + ld([posting("B"), {"@type": ["JobPosting"], "title": "C", "url": "https://x.example.com/j/c"}])
    )
    assert [p["title"] for p in extract_job_postings(html)] == ["A", "B", "C"]


def test_normalize_posting_fields():
    job = normalize_posting(posting(
        jobLocationType="TELECOMMUTE", identifier={"@type": "PropertyValue", "value": "REQ-9"},
        baseSalary={"@type": "MonetaryAmount", "currency": "INR",
                    "value": {"@type": "QuantitativeValue", "minValue": 1500000, "maxValue": 2500000, "unitText": "YEAR"}},
        validThrough="2026-12-31T00:00:00Z",
    ), "https://acme.example.com/careers", "Acme", None)
    assert job.external_id == "REQ-9" and job.workplace_type == "remote"
    assert (job.city, job.country) == ("Bengaluru", "India")
    assert (job.salary_min, job.salary_max, job.salary_currency, job.salary_period) == (1500000, 2500000, "INR", "year")
    assert job.employment_type == "full_time" and job.experience_min_years == 3
    assert {"Python", "PostgreSQL"} <= set(job.required_skills)
    assert job.application_deadline is not None


def test_posting_without_salary_has_none():
    job = normalize_posting(posting(), "https://acme.example.com/careers", "Acme", None)
    assert job.salary_min is None and job.salary_currency is None


def test_job_links_same_site_only():
    html = """
      <a href="/careers/jobs/1">One</a><a href="https://acme.example.com/careers/jobs/2">Two</a>
      <a href="https://jobs.acme.example.com/positions/3">Three (subdomain ok)</a>
      <a href="https://evil.example.org/careers/jobs/4">External</a>
      <a href="/about">About</a><a href="/careers/jobs/1">Dup</a><a href="/careers/brochure.pdf">PDF</a>
      <a href="mailto:hr@acme.example.com">Mail</a>
    """
    links = extract_job_links(html, "https://acme.example.com/careers", limit=10)
    assert links == ["https://acme.example.com/careers/jobs/1", "https://acme.example.com/careers/jobs/2",
                     "https://jobs.acme.example.com/positions/3"]


def test_jsonld_crawl_listing_and_detail_pages():
    listing = '<a href="/careers/jobs/1">a</a><a href="/careers/jobs/2">b</a>'
    pages = {
        "https://acme.example.com/careers": (200, listing),
        "https://acme.example.com/careers/jobs/1": (200, ld(posting("Backend Engineer", "https://acme.example.com/careers/jobs/1"))),
        "https://acme.example.com/careers/jobs/2": (200, ld(posting("Frontend Engineer", "https://acme.example.com/careers/jobs/2"))),
    }
    handler, _ = site(pages)
    cfg = CS.validate_config({"career_url": "https://acme.example.com/careers", "company_name": "Acme"})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert result["strategy"] == "jsonld" and result["crawl_complete"] is True
    assert sorted(j.title for j in result["jobs"]) == ["Backend Engineer", "Frontend Engineer"]


def test_page_cap_marks_crawl_partial():
    listing = "".join(f'<a href="/careers/jobs/{i}">j</a>' for i in range(10))
    pages = {"https://acme.example.com/careers": (200, listing)}
    for i in range(10):
        pages[f"https://acme.example.com/careers/jobs/{i}"] = (200, ld(posting(f"Job {i}", f"https://acme.example.com/careers/jobs/{i}")))
    handler, calls = site(pages)
    cfg = CS.validate_config({"career_url": "https://acme.example.com/careers", "company_name": "Acme", "max_pages": 3})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert result["pages"] == 3 and len(result["jobs"]) == 2
    assert result["crawl_complete"] is False
    assert len([c for c in calls if "/jobs/" in c]) == 2


def test_no_structured_data_returns_helpful_note():
    handler, _ = site({"https://acme.example.com/careers": (200, "<div id=app></div>")})
    cfg = CS.validate_config({"career_url": "https://acme.example.com/careers", "company_name": "Acme"})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert result["jobs"] == [] and any("JavaScript" in n for n in result["notes"])


def test_blocked_career_page_is_a_fetch_error():
    handler, _ = site({"https://acme.example.com/careers": (403, "no")})
    cfg = CS.validate_config({"career_url": "https://acme.example.com/careers", "company_name": "Acme"})
    with pytest.raises(ConnectorFetchError, match="refused"):
        collect_career_site(cfg, client=mock_client(handler))


def test_config_validation():
    cfg = CS.validate_config({"career_url": "acme.example.com/careers", "company_name": " Acme ", "max_pages": "5"})
    assert cfg == {"career_url": "https://acme.example.com/careers", "company_name": "Acme", "max_pages": 5}
    for bad in ({"career_url": "https://acme.example.com"}, {"company_name": "A"},
                {"career_url": "https://acme.example.com", "company_name": "A", "max_pages": 99}):
        with pytest.raises(ConnectorConfigError):
            CS.validate_config(bad)


# ---------------------------------------------------------------------------
# Ingestion + admin API
# ---------------------------------------------------------------------------
def test_partial_crawl_never_expires_jobs(db_session, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import select

    from app.db.job_models import Job
    from app.services.jobs.ingestion_service import create_source, run_ingestion

    full = {"https://acme.example.com/careers": (200, ld(posting("A", "https://acme.example.com/careers/jobs/a"),
                                                          posting("B", "https://acme.example.com/careers/jobs/b")))}
    handler, _ = site(full)
    source = create_source(db_session, name="Acme careers", provider="career_site",
                           configuration={"career_url": "https://acme.example.com/careers", "company_name": "Acme"})
    now = datetime(2026, 10, 24, tzinfo=timezone.utc)
    run = run_ingestion(db_session, source, client=mock_client(handler), now=now)
    assert run.records_created == 2 and "structured data" in run.notes
    assert source.configuration["last_strategy"] == "jsonld"

    # Next crawl hits the page cap (partial) and only sees A: B must stay active.
    listing = "".join(f'<a href="/careers/jobs/{i}">j</a>' for i in range(40))
    partial = {"https://acme.example.com/careers": (200, listing + ld(posting("A", "https://acme.example.com/careers/jobs/a")))}
    handler2, _ = site(partial)
    run_ingestion(db_session, source, client=mock_client(handler2), now=now + timedelta(days=30))
    statuses = dict(db_session.execute(select(Job.title, Job.status)).all())
    assert statuses == {"A": "active", "B": "active"}


def test_admin_preview_and_create(client, auth_as, sql_engine, monkeypatch):
    import app.routers.admin_jobs as admin_jobs

    handler, _ = site({"https://acme.example.com/careers": (200, ld(posting()))})
    real = admin_jobs.collect_career_site
    monkeypatch.setattr(admin_jobs, "collect_career_site", lambda cfg: real(cfg, client=mock_client(handler)))

    auth_as("plain", "plain@example.com")
    body = {"career_url": "https://acme.example.com/careers", "company_name": "Acme"}
    assert client.post("/api/v1/admin/career-sites/preview", json=body).status_code == 403

    auth_as("admin-1", "admin@example.com", admin=True)
    preview = client.post("/api/v1/admin/career-sites/preview", json=body)
    assert preview.status_code == 200, preview.text
    data = preview.json()
    assert data["strategy"] == "jsonld" and data["total_found"] == 1
    assert data["sample"][0]["title"] == "Backend Engineer"

    blocked = client.post("/api/v1/admin/career-sites/preview",
                          json={"career_url": "https://www.linkedin.com/jobs", "company_name": "X"})
    assert blocked.status_code == 422 and "does not permit" in blocked.json()["detail"]

    created = client.post("/api/v1/admin/job-sources", json={
        "name": "Acme careers", "provider": "career_site",
        "configuration": {"career_url": "https://acme.example.com/careers", "company_name": "Acme"}})
    assert created.status_code == 201
    assert created.json()["source_type"] == "company_career_site"
    assert created.json()["stale_days"] == 7


# ---------------------------------------------------------------------------
# BeautifulSoup HTML scraping (pages without structured data)
# ---------------------------------------------------------------------------
from app.services.jobs.career_site_connector import extract_html_job  # noqa: E402

JOB_HTML = """
<html><head><title>Senior Python Developer | Acme Careers</title>
<link rel="canonical" href="https://acme.example.com/careers/jobs/senior-python-developer"></head>
<body><nav><a href="/">Home</a> Careers menu with requirements text</nav>
<h1>Senior Python Developer</h1>
<span class="job-location">Pune, India</span><span class="employment-type">Full-time</span>
<div class="job-description">
  <h2>About the role</h2><p>Build APIs with Python, Django and PostgreSQL for millions of users.</p>
  <h2>Responsibilities</h2><ul><li>Design services</li><li>Review code</li></ul>
  <h2>Requirements</h2><ul><li>5+ years of experience with Python</li><li>Docker and AWS</li></ul>
  <script>alert('x')</script>
</div>
<footer>Apply today. Equal opportunity employer.</footer></body></html>
"""


def test_html_job_page_is_scraped_with_beautifulsoup():
    job = extract_html_job(JOB_HTML, "https://acme.example.com/careers/jobs/senior-python-developer?utm_source=x",
                           "Acme", None)
    assert job is not None
    assert job.title == "Senior Python Developer"
    assert job.application_url == "https://acme.example.com/careers/jobs/senior-python-developer"
    assert (job.location, job.city, job.country) == ("Pune, India", "Pune", "India")
    assert job.employment_type == "full_time"
    assert job.experience_min_years == 5 and job.seniority_level == "senior"
    assert {"Python", "Django", "PostgreSQL", "Docker", "AWS"} <= set(job.required_skills)
    assert "<script" not in job.description and "alert" not in job.description
    assert "Careers menu" not in job.description_text  # nav stripped
    assert job.salary_min is None  # never invented


@pytest.mark.parametrize("html", [
    "<html><h1>Careers</h1><div>" + "We are hiring great people. " * 30 + "</div></html>",
    "<html><h1>Our Blog Post</h1><div>" + "Lovely weather and coffee today. " * 30 + "</div></html>",
    "<html><h1>Backend Engineer</h1><p>Short.</p></html>",
    "<html><body><div>no heading</div></body></html>",
])
def test_non_job_pages_are_not_scraped_as_jobs(html):
    assert extract_html_job(html, "https://acme.example.com/careers/x", "Acme", None) is None


def test_crawl_uses_html_scraping_when_no_structured_data():
    listing = '<a href="/careers/jobs/senior-python-developer">Senior Python Developer</a><a href="/careers/jobs/about">x</a>'
    pages = {
        "https://acme.example.com/careers": (200, listing),
        "https://acme.example.com/careers/jobs/senior-python-developer": (200, JOB_HTML),
        "https://acme.example.com/careers/jobs/about": (200, "<h1>Life at Acme</h1><p>Fun.</p>"),
    }
    handler, _ = site(pages)
    cfg = CS.validate_config({"career_url": "https://acme.example.com/careers", "company_name": "Acme"})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert result["strategy"] == "html"
    assert [j.title for j in result["jobs"]] == ["Senior Python Developer"]
    assert any("BeautifulSoup" in n and "1 from page HTML" in n for n in result["notes"])


def test_structured_data_preferred_over_html_on_same_page():
    page = ld(posting("Data Engineer", "https://acme.example.com/careers/jobs/1")) + JOB_HTML
    pages = {"https://acme.example.com/careers": (200, '<a href="/careers/jobs/1">x</a>'),
             "https://acme.example.com/careers/jobs/1": (200, page)}
    handler, _ = site(pages)
    cfg = CS.validate_config({"career_url": "https://acme.example.com/careers", "company_name": "Acme"})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert [j.title for j in result["jobs"]] == ["Data Engineer"] and result["strategy"] == "jsonld"


def test_nofollow_links_and_base_href():
    html = ('<base href="https://acme.example.com/en/">'
            '<a href="careers/jobs/1">a</a><a rel="nofollow" href="careers/jobs/2">b</a>')
    links = extract_job_links(html, "https://acme.example.com/careers", limit=10)
    assert links == ["https://acme.example.com/en/careers/jobs/1"]


def test_culture_page_with_job_words_in_prose_is_rejected():
    html = ("<html><h1>Compatibility Working at Stripe is not for everyone</h1><main>"
            + "<p>Our requirements for culture fit and the experience of working here matter. "
              "We value skills, responsibilities and qualifications in everything we do.</p>" * 5
            + "</main></html>")
    assert extract_html_job(html, "https://acme.example.com/careers/compatibility", "Acme", None) is None


# ---------------------------------------------------------------------------
# Anti-bot challenges and separate job portals (e.g. IBM)
# ---------------------------------------------------------------------------
from app.services.jobs.career_site_connector import find_job_portal, soup_of  # noqa: E402
from app.services.jobs.safe_fetch import bot_challenge  # noqa: E402


@pytest.mark.parametrize("status,headers,expected", [
    (202, {"x-amzn-waf-action": "challenge"}, "AWS WAF"),
    (403, {"cf-mitigated": "challenge"}, "Cloudflare"),
    (202, {}, "empty 202"),
    (200, {}, None),
])
def test_bot_challenge_detection(status, headers, expected):
    response = httpx.Response(status, headers=headers, content=b"" if status == 202 else b"ok")
    result = bot_challenge(response)
    assert (result is None) if expected is None else (expected in result)


def test_waf_challenge_is_reported_not_bypassed():
    client = mock_client(lambda r: httpx.Response(202, headers={"x-amzn-waf-action": "challenge"}))
    with pytest.raises(FetchBlocked, match="does not bypass anti-bot protection"):
        fetch("https://careers.acme.example.com/jobs", client=client)


def test_find_job_portal_in_links_and_inline_json():
    html = ('<a href="https://www.acme.example.com/about">x</a>'
            '<script>var cfg = {"url":"https:\\/\\/careers.acme.example.com\\/en_US\\/careers\\/SearchJobs"};</script>')
    assert find_job_portal(soup_of(html), "https://www.acme.example.com/careers/search") == "https://careers.acme.example.com/"
    assert find_job_portal(soup_of('<a href="https://careers.globex.org/">x</a>'),
                           "https://www.acmecorp.com/careers") is None


def test_js_page_with_protected_portal_gives_clear_error():
    page = '<div id="app"></div><script>{"u":"https:\\/\\/careers.acme.example.com\\/jobs"}</script>'

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if request.url.host == "careers.acme.example.com":
            return httpx.Response(202, headers={"x-amzn-waf-action": "challenge"})
        return httpx.Response(200, text=page, headers={"Content-Type": "text/html"})

    cfg = CS.validate_config({"career_url": "https://www.acme.example.com/careers/search", "company_name": "Acme"})
    with pytest.raises(ConnectorFetchError, match="loaded by JavaScript.*AWS WAF"):
        collect_career_site(cfg, client=mock_client(handler))


def test_portal_with_ats_is_followed():
    page = '<div id="app"></div><a href="https://jobs.acme.example.com/">Search jobs</a>'
    portal = '<script src="https://boards.greenhouse.io/embed/job_board/js?for=acme"></script>'

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        if request.url.host == "boards-api.greenhouse.io":
            return httpx.Response(200, json={"jobs": [{"id": 7, "title": "SRE", "absolute_url": "https://boards.greenhouse.io/acme/jobs/7"}]})
        body = portal if request.url.host == "jobs.acme.example.com" else page
        return httpx.Response(200, text=body, headers={"Content-Type": "text/html"})

    cfg = CS.validate_config({"career_url": "https://www.acme.example.com/careers", "company_name": "Acme"})
    result = collect_career_site(cfg, client=mock_client(handler))
    assert result["strategy"] == "ats:greenhouse" and [j.title for j in result["jobs"]] == ["SRE"]


def test_sister_domain_job_portal_is_followed_but_unrelated_sites_are_not():
    html = ('<a href="https://careers.zohocorp.com/jobs/Careers/1/Engineer">a</a>'
            '<a href="https://jobs.randomsite.com/jobs/2">b</a>'
            '<a href="https://www.zohocorp.com/jobs/3">c (not a careers subdomain)</a>')
    links = extract_job_links(html, "https://www.zoho.com/careers/", limit=10)
    assert links == ["https://careers.zohocorp.com/jobs/Careers/1/Engineer"]


def test_job_information_headings_are_accepted():
    html = ("<html><h1>Technical Support Engineers</h1><div class='job-description'>"
            "<h3>Job Information</h3><p>Chennai, Tamil Nadu, India. Full time role for graduates.</p>"
            "<h3>Job Description</h3><p>Help customers troubleshoot SaaS products over chat, email and phone "
            "with strong communication skills and patience.</p></div></html>")
    job = extract_html_job(html, "https://careers.zohocorp.com/jobs/Careers/1/x", "Zoho", None)
    assert job is not None and job.title == "Technical Support Engineers"