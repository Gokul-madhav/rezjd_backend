"""Normalization, sanitization, skill extraction and hashing."""
from __future__ import annotations

from datetime import timezone

import pytest

from app.services.jobs.base_connector import NormalizedJob
from app.services.jobs.normalization import (
    canonical_url,
    extract_experience_years,
    infer_seniority,
    normalize_employment_type,
    normalize_key,
    normalize_workplace_type,
    parse_datetime,
    parse_location,
    safe_url,
    sanitize_html,
    to_decimal,
)
from app.services.jobs.skills_vocab import canonical_skill, dedupe_skills, extract_skills, skill_key


@pytest.mark.parametrize("raw,expected", [
    ("Full-time", "full_time"), ("Regular Full Time (Salary)", "full_time"),
    ("Part time", "part_time"), ("Intern", "internship"), ("Contractor", "contract"),
    ("Fixed-term", "contract"), ("Seasonal", "temporary"), ("Volunteer", "other"),
    (None, None), ("", None),
])
def test_employment_type(raw, expected):
    assert normalize_employment_type(raw) == expected


@pytest.mark.parametrize("explicit,location,expected", [
    ("remote", None, "remote"), ("Hybrid", None, "hybrid"), ("on-site", None, "onsite"),
    (None, "Remote, India", "remote"), (None, "London (Hybrid)", "hybrid"),
    (None, "Bengaluru, India", "unknown"), (None, None, "unknown"), ("weird", "Paris", "unknown"),
])
def test_workplace_type_never_guesses_remote(explicit, location, expected):
    assert normalize_workplace_type(explicit, location) == expected


def test_sanitize_html_strips_dangerous_content():
    raw = ('<p onclick="x()">Hello <b>world</b></p><script>alert(1)</script>'
           '<a href="javascript:alert(1)">bad</a><a href="https://ok.io/x">ok</a>'
           '<img src=x onerror=alert(1)><iframe src="https://evil"></iframe><style>p{}</style>')
    clean, text = sanitize_html(raw)
    assert "<script" not in clean and "alert(1)" not in clean
    assert "onclick" not in clean and "onerror" not in clean and "<img" not in clean
    assert "<iframe" not in clean and "javascript:" not in clean
    assert '<a href="https://ok.io/x" target="_blank" rel="noopener noreferrer nofollow">' in clean
    assert "<p>Hello <b>world</b></p>" in clean
    assert text.startswith("Hello world")


def test_sanitize_html_handles_entity_escaped_markup():
    clean, text = sanitize_html("&lt;p&gt;Use &amp;lt;Python&amp;gt;&lt;/p&gt;&lt;script&gt;x&lt;/script&gt;")
    assert clean.startswith("<p>") and "<script" not in clean
    assert "Python" in text


def test_sanitize_html_closes_unbalanced_tags_and_empty():
    clean, _ = sanitize_html("<ul><li>One<li>Two")
    assert clean.count("<ul>") == clean.count("</ul>") == 1
    assert sanitize_html(None) == (None, None)
    assert sanitize_html("") == (None, None)


@pytest.mark.parametrize("value,ok", [
    ("https://jobs.lever.co/acme/1", True), ("http://x.io", True),
    ("javascript:alert(1)", False), ("data:text/html,x", False), ("ftp://x.io", False),
    ("https://localhost", False), ("https://user:pw@x.io", False), ("not a url", False),
    ("https://x.io/a b", False), (None, False), (123, False),
])
def test_safe_url(value, ok):
    assert (safe_url(value) is not None) is ok


def test_canonical_url_strips_tracking_and_www():
    a = canonical_url("https://www.Boards.greenhouse.io/acme/jobs/1/?gh_src=abc&utm_source=x&id=2")
    b = canonical_url("https://boards.greenhouse.io/acme/jobs/1?id=2")
    assert a == b == "https://boards.greenhouse.io/acme/jobs/1?id=2"


def test_parse_datetime_is_timezone_aware():
    d = parse_datetime("2026-09-30T10:00:00-04:00")
    assert d.tzinfo is timezone.utc and d.hour == 14
    assert parse_datetime(1760000000000).tzinfo is timezone.utc
    assert parse_datetime("2026-01-01T00:00:00").tzinfo is timezone.utc
    assert parse_datetime("garbage") is None and parse_datetime(None) is None


@pytest.mark.parametrize("loc,expected", [
    ("Bengaluru, India", ("Bengaluru", "India")),
    ("San Francisco, CA", ("San Francisco", "United States")),
    ("Remote, United Kingdom", (None, "United Kingdom")),
    ("Remote", (None, None)),
    ("Berlin", ("Berlin", None)),
    (None, (None, None)),
])
def test_parse_location(loc, expected):
    assert parse_location(loc) == expected


def test_salary_decimal_rejects_garbage():
    assert to_decimal(None) is None and to_decimal(True) is None
    assert to_decimal("abc") is None and to_decimal(-5) is None
    assert str(to_decimal(123456.789)) == "123456.79"


@pytest.mark.parametrize("text,expected", [
    ("You have 5+ years of experience building APIs", (5, None)),
    ("3-5 years of professional experience", (3, 5)),
    ("at least 2 years of relevant experience", (2, None)),
    ("We have 10 years of history", (None, None)),
    ("", (None, None)),
])
def test_experience_extraction_is_conservative(text, expected):
    assert extract_experience_years(text) == expected


@pytest.mark.parametrize("title,level", [
    ("Senior Software Engineer", "senior"), ("Staff Engineer", "lead"),
    ("Software Engineering Intern", "intern"), ("VP of Engineering", "executive"),
    ("Backend Engineer", None),
])
def test_seniority_from_title(title, level):
    assert infer_seniority(title) == level


def test_skill_aliases_and_dedupe():
    assert canonical_skill("golang") == "Go"
    assert canonical_skill("ReactJS") == "React"
    assert skill_key(" Postgres ") == skill_key("PostgreSQL")
    assert skill_key("Java") != skill_key("JavaScript")
    assert dedupe_skills(["k8s", "Kubernetes", "python", "Python3", ""]) == ["Kubernetes", "Python"]


def test_skill_extraction_avoids_false_positives():
    text = "We go to great lengths. Experience with Python, React.js and AWS. Java is a plus."
    skills = extract_skills(text)
    assert {"Python", "React", "AWS", "Java"} <= set(skills)
    assert "Go" not in skills and "JavaScript" not in skills
    assert "Go" in extract_skills("Backend services written in Go and Rust")


def test_normalize_key_company_suffixes():
    assert normalize_key("Acme, Inc.", company=True) == normalize_key("ACME", company=True) == "acme"


def test_content_hash_changes_with_content_only():
    base = dict(external_id="1", title="Engineer", company_name="Acme",
                application_url="https://x.io/1", description_text="A")
    a = NormalizedJob(**base).finalize()
    b = NormalizedJob(**base).finalize()
    c = NormalizedJob(**{**base, "description_text": "B"}).finalize()
    assert a.content_hash == b.content_hash != c.content_hash


def test_missing_salary_stays_missing():
    job = NormalizedJob(external_id="1", title="E", company_name="A",
                        application_url="https://x.io/1", salary_currency="USD").finalize()
    assert job.salary_min is None and job.salary_currency is None
