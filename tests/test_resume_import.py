"""Rule-based resume parsing and Career Workspace import (no AI calls)."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.db import Base
from app.db.session import configure_test_engine, reset_test_engine
from app.services.resume_parser import parse_resume

RESUME_A = """Jane Doe
Backend Engineer | Bengaluru, India | jane@example.com | +91 98765 43210 | linkedin.com/in/janedoe
SUMMARY
Backend engineer with 4 years building Python/FastAPI services.
EXPERIENCE
Backend Engineer, Acme Corp, Bengaluru (Mar 2022 - Present)
- Reduced API latency 45% with Redis caching
- Built CI/CD for 12 microservices
Software Engineer, Beta Ltd (Jul 2020 - Feb 2022)
- Built Django REST APIs serving 1M requests/day
PROJECTS
RezJd - AI resume builder (Python, FastAPI, React)
EDUCATION
B.Tech Computer Science, IIT Madras, 2016 - 2020, CGPA 8.7
SKILLS
Python, Go, SQL, FastAPI, Django, PostgreSQL, Docker, AWS
CERTIFICATIONS
- AWS Certified Solutions Architect \u2013 Associate (2023)
LANGUAGES
English, Hindi, Tamil
"""

RESUME_B = """RAHUL SHARMA
rahul.sharma@gmail.com | 9876543210 | github.com/rahuls | Pune, Maharashtra
Professional Experience
Acme Technologies                                   Jan 2021 \u2013 Present
Senior Software Developer | Pune
\u2022 Led a team of 5 to build a payments platform
\u2022 Improved throughput by 3x
Infosys | Systems Engineer | Aug 2018 - Dec 2020
\u2022 Maintained Java microservices for a banking client
Education
Bachelor of Technology in Computer Engineering
Savitribai Phule Pune University | 2014 - 2018 | 78%
Technical Skills
Languages: Java, Python, JavaScript
Frameworks: Spring Boot, React, Node.js
Projects
Expense Tracker | React, Firebase
\u2022 Built a PWA used by 2k users
Tech: React, Firebase, Tailwind
Achievements
\u2022 Winner, Smart India Hackathon 2017
"""


def test_parser_profile_and_sections():
    data = parse_resume(RESUME_A)
    profile = data["profile"]
    assert profile["full_name"] == "Jane Doe"
    assert profile["professional_title"] == "Backend Engineer"
    assert profile["email"] == "jane@example.com"
    assert profile["phone"] == "+91 98765 43210"
    assert profile["location"] == "Bengaluru, India"
    assert "linkedin.com/in/janedoe" in profile["linkedin_url"]
    assert profile["years_of_experience"] == 4.0

    acme, beta = data["experiences"]
    assert (acme["company_name"], acme["job_title"]) == ("Acme Corp", "Backend Engineer")
    assert acme["start_date"] == "2022-03" and acme["is_current"] and acme["end_date"] is None
    assert len(acme["achievements"]) == 2
    assert (beta["start_date"], beta["end_date"]) == ("2020-07", "2022-02")

    edu = data["educations"][0]
    assert edu["institution"] == "IIT Madras"
    assert edu["degree"] == "B.Tech" and edu["field_of_study"] == "Computer Science"
    assert edu["grade"] == "CGPA 8.7"

    assert data["projects"][0]["name"] == "RezJd"
    assert data["projects"][0]["technologies"] == ["Python", "FastAPI", "React"]
    assert len(data["skills"]) == 8
    assert data["certifications"][0].startswith("AWS Certified")
    assert data["languages"] == ["English", "Hindi", "Tamil"]


def test_parser_alternate_layout_and_skill_categories():
    data = parse_resume(RESUME_B, ["https://www.linkedin.com/in/rahul-s"])
    profile = data["profile"]
    assert profile["full_name"] == "Rahul Sharma"
    assert profile["linkedin_url"] == "https://www.linkedin.com/in/rahul-s"
    assert "github.com/rahuls" in profile["github_url"]

    acme = data["experiences"][0]
    assert acme["job_title"] == "Senior Software Developer"
    assert acme["is_current"] and acme["start_date"] == "2021-01"
    assert data["educations"][0]["degree"] == "Bachelor of Technology"
    assert data["educations"][0]["field_of_study"] == "Computer Engineering"
    assert ("Spring Boot", "Frameworks") in [(s["name"], s["category"]) for s in data["skills"]]
    assert len(data["projects"]) == 1
    assert "Tailwind" in data["projects"][0]["technologies"]
    assert data["awards"] == ["Winner, Smart India Hackathon 2017"]


def test_parser_handles_empty_and_garbage():
    assert parse_resume("")["experiences"] == []
    data = parse_resume("just some words without structure")
    assert data["experiences"] == [] and data["skills"] == []


@pytest.fixture()
def workspace_client(client, auth_as):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    configure_test_engine(engine)
    auth_as("firebase-import-user", "import@example.com")
    try:
        yield client
    finally:
        reset_test_engine()
        engine.dispose()


def test_import_requires_auth(client):
    response = client.post("/api/v1/profile/me/import-resume", json={"resume_text": "x"})
    assert response.status_code in (401, 403)


def test_import_makes_no_ai_call(workspace_client, monkeypatch):
    from app.services import gpt_service

    def fail(*args, **kwargs):
        raise AssertionError("OpenAI must not be called")

    monkeypatch.setattr(gpt_service, "_get_client", fail)
    response = workspace_client.post(
        "/api/v1/profile/me/import-resume", json={"resume_text": RESUME_A}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["profile_updated"] is True
    assert body["added"]["experience"] == 2
    assert body["added"]["education"] == 1
    assert body["added"]["projects"] == 1
    assert body["added"]["skills"] == 8
    assert body["added"]["other_details"] == 4

    profile = workspace_client.get("/api/v1/profile/me").json()
    assert profile["languages"] == ["English", "Hindi", "Tamil"]
    assert profile["certifications"][0].startswith("AWS Certified")
    exp = workspace_client.get("/api/v1/experience").json()
    assert exp[0]["start_date"] == "2022-03-01" and exp[0]["is_current"] is True


def test_import_merges_without_duplicates_or_overwrites(workspace_client):
    workspace_client.post("/api/v1/experience", json={
        "company_name": "ACME CORP", "job_title": "backend engineer", "description": "Mine",
    })
    workspace_client.put("/api/v1/profile/me", json={"languages": ["German"]})

    first = workspace_client.post(
        "/api/v1/profile/me/import-resume", json={"resume_text": RESUME_A}
    ).json()
    assert first["added"]["experience"] == 1
    second = workspace_client.post(
        "/api/v1/profile/me/import-resume", json={"resume_text": RESUME_A}
    ).json()
    assert all(v == 0 for v in second["added"].values())

    exp = workspace_client.get("/api/v1/experience").json()
    assert len(exp) == 2
    assert any(e["description"] == "Mine" for e in exp)
    profile = workspace_client.get("/api/v1/profile/me").json()
    assert profile["languages"] == ["German", "English", "Hindi", "Tamil"]


def test_profile_extras_round_trip(workspace_client):
    response = workspace_client.put("/api/v1/profile/me", json={
        "certifications": ["CKA", "cka", " "],
        "interests": ["Chess"],
    })
    assert response.status_code == 200, response.text
    assert response.json()["certifications"] == ["CKA"]
    assert response.json()["interests"] == ["Chess"]
