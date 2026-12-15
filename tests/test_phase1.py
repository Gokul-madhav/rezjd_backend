"""Phase 1 Career Workspace tests.

All tests use an isolated in-memory SQLite database bound through the same
session factory used in production.  No Supabase/Firebase/OpenAI network calls
are made.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
from app.db import Base
from app.db.models import Resume, ResumeVersion, User, UserSkill
from app.db.session import (
    DatabaseUnavailable,
    _is_supabase_pooler,
    check_database,
    configure_test_engine,
    get_engine,
    normalize_database_url,
    reset_test_engine,
)
from app.auth import get_current_user
from app.deps import get_db
from app.services.career import normalize_skill_name
from tests.conftest import seed_analysis

BACKEND_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def career_engine():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    configure_test_engine(engine)
    try:
        yield engine
    finally:
        reset_test_engine()
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture()
def career_client(career_engine, client, auth_as):
    auth_as("firebase-user-1", "person@example.com")
    return client


def _session(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)()


def _count(engine, model) -> int:
    with _session(engine) as db:
        return db.query(model).count()


# ---------------------------------------------------------------------------
# Configuration and health
# ---------------------------------------------------------------------------
def test_normalize_supabase_urls():
    direct = normalize_database_url(
        "postgres://u:p@db.abcdefgh.supabase.co:5432/postgres"
    )
    assert direct.startswith("postgresql+psycopg://")
    assert "sslmode=require" in direct

    already = normalize_database_url(
        "postgresql://u:p@aws-0-ap-south-1.pooler.supabase.com:6543/postgres?sslmode=require"
    )
    assert already.startswith("postgresql+psycopg://")
    assert already.count("sslmode=require") == 1
    assert _is_supabase_pooler(already) is True
    assert _is_supabase_pooler("postgresql+psycopg://localhost:5432/rezjd") is False


def test_engine_is_not_created_without_configuration():
    reset_test_engine()
    with pytest.raises(DatabaseUnavailable):
        get_engine()
    assert check_database() == {"status": "not_configured", "configured": False}


def test_database_health_check_uses_test_engine(career_engine):
    # The fixture binds a working SQLite engine, so this is a real SELECT 1.
    assert check_database() == {"status": "ok", "configured": True}


def test_health_endpoint_does_not_leak_credentials(client, career_engine):
    response = client.get("/healthz/database")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "configured": True}
    lowered = response.text.lower()
    assert "password" not in lowered
    assert "postgres://" not in lowered


def test_migration_upgrades_and_downgrades_clean_database(tmp_path):
    db_path = tmp_path / "migration.db"
    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")

    command.upgrade(cfg, "head")
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        tables = set(inspect(engine).get_table_names())
        expected = {
            "users",
            "career_profiles",
            "educations",
            "experiences",
            "skills",
            "user_skills",
            "projects",
            "resumes",
            "resume_versions",
        }
        assert expected.issubset(tables)
        with engine.connect() as connection:
            assert connection.execute(text("SELECT COUNT(*) FROM users")).scalar() == 0
    finally:
        engine.dispose()

    command.downgrade(cfg, "base")
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        remaining = set(inspect(engine).get_table_names())
        assert remaining == {"alembic_version"}
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Authentication and user provisioning
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/api/v1/profile/me"),
        ("GET", "/api/v1/profile/me/completion"),
        ("GET", "/api/v1/education"),
        ("GET", "/api/v1/experience"),
        ("GET", "/api/v1/projects"),
        ("GET", "/api/v1/profile/me/skills"),
        ("GET", "/api/v1/skills"),
        ("GET", "/api/v1/resumes"),
    ],
)
def test_workspace_endpoints_require_auth(client, career_engine, method, path):
    response = client.request(method, path)
    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"


def test_user_is_created_once_and_idempotently(career_client, career_engine):
    first = career_client.get("/api/v1/profile/me")
    second = career_client.get("/api/v1/profile/me")
    assert first.status_code == 404
    assert second.status_code == 404
    assert _count(career_engine, User) == 1
    with _session(career_engine) as db:
        user = db.query(User).one()
        assert user.firebase_uid == "firebase-user-1"
        assert user.email == "person@example.com"


def test_cross_user_profile_data_is_isolated(career_client, auth_as):
    created = career_client.put(
        "/api/v1/profile/me", json={"full_name": "User One", "target_roles": ["Backend"]}
    )
    assert created.status_code == 200

    auth_as("firebase-user-2", "two@example.com")
    other = career_client.get("/api/v1/profile/me")
    assert other.status_code == 404
    own = career_client.put(
        "/api/v1/profile/me", json={"full_name": "User Two"}
    )
    assert own.json()["full_name"] == "User Two"


def test_database_unavailable_returns_503(career_client, monkeypatch):
    def fail():
        raise DatabaseUnavailable("not configured")

    main.app.dependency_overrides[get_db] = fail
    response = career_client.get("/api/v1/education")
    assert response.status_code == 503
    assert "postgres" not in response.text.lower()
    assert "password" not in response.text.lower()


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------
def test_profile_create_read_update_and_completion(career_client, career_engine):
    payload = {
        "full_name": "Ada Lovelace",
        "professional_title": "Backend Engineer",
        "email": "ada@example.com",
        "phone": "+91 9000000000",
        "location": "Bengaluru",
        "professional_summary": "I build reliable APIs.",
        "linkedin_url": "linkedin.com/in/ada",
        "target_roles": ["Backend Engineer", "backend engineer", " Platform Engineer "],
        "preferred_locations": ["Remote"],
        "years_of_experience": 4.5,
    }
    created = career_client.put("/api/v1/profile/me", json=payload)
    assert created.status_code == 200, created.text
    body = created.json()
    assert body["full_name"] == "Ada Lovelace"
    assert body["linkedin_url"].startswith("https://")
    assert body["target_roles"] == ["Backend Engineer", "Platform Engineer"]

    fetched = career_client.get("/api/v1/profile/me")
    assert fetched.status_code == 200
    assert fetched.json()["professional_title"] == "Backend Engineer"

    patched = career_client.put(
        "/api/v1/profile/me", json={"full_name": "Ada L."}
    )
    assert patched.json()["full_name"] == "Ada L."
    assert patched.json()["professional_title"] == "Backend Engineer"

    completion = career_client.get("/api/v1/profile/me/completion")
    assert completion.status_code == 200
    data = completion.json()
    assert 0 < data["percentage"] <= 100
    assert "education" in data["missing_fields"]
    assert data["has_profile"] is True
    assert data["counts"]["education"] == 0


def test_profile_validation_rejects_bad_values(career_client):
    assert career_client.put(
        "/api/v1/profile/me", json={"email": "not-an-email"}
    ).status_code == 422
    assert career_client.put(
        "/api/v1/profile/me", json={"years_of_experience": 99}
    ).status_code == 422
    assert career_client.put(
        "/api/v1/profile/me", json={"full_name": "x" * 201}
    ).status_code == 422


# ---------------------------------------------------------------------------
# Education
# ---------------------------------------------------------------------------
def test_education_crud_and_validation(career_client, auth_as):
    invalid = career_client.post(
        "/api/v1/education",
        json={
            "institution": "Example University",
            "start_date": "2022-01-01",
            "end_date": "2021-01-01",
        },
    )
    assert invalid.status_code == 422

    ongoing_with_end = career_client.post(
        "/api/v1/education",
        json={
            "institution": "Example University",
            "is_current": True,
            "end_date": "2024-01-01",
        },
    )
    assert ongoing_with_end.status_code == 422

    created = career_client.post(
        "/api/v1/education",
        json={
            "institution": "Example University",
            "degree": "B.Tech",
            "field_of_study": "Computer Science",
            "start_date": "2020-08-01",
            "end_date": "2024-05-01",
            "grade": "8.7 CGPA",
            "display_order": 1,
        },
    )
    assert created.status_code == 201, created.text
    education_id = created.json()["id"]

    listed = career_client.get("/api/v1/education")
    assert [item["id"] for item in listed.json()] == [education_id]

    updated = career_client.patch(
        f"/api/v1/education/{education_id}", json={"grade": "9.0 CGPA"}
    )
    assert updated.status_code == 200
    assert updated.json()["grade"] == "9.0 CGPA"

    bad_patch = career_client.patch(
        f"/api/v1/education/{education_id}", json={"start_date": "2025-01-01"}
    )
    assert bad_patch.status_code == 422

    auth_as("firebase-user-2", "two@example.com")
    assert career_client.get(f"/api/v1/education/{education_id}").status_code == 404
    assert career_client.patch(
        f"/api/v1/education/{education_id}", json={"grade": "X"}
    ).status_code == 404
    assert career_client.delete(f"/api/v1/education/{education_id}").status_code == 404

    auth_as("firebase-user-1", "person@example.com")
    deleted = career_client.delete(f"/api/v1/education/{education_id}")
    assert deleted.status_code == 204
    assert career_client.get(f"/api/v1/education/{education_id}").status_code == 404


# ---------------------------------------------------------------------------
# Experience and projects
# ---------------------------------------------------------------------------
def test_experience_crud_and_cross_user_access(career_client, auth_as):
    created = career_client.post(
        "/api/v1/experience",
        json={
            "company_name": "Acme",
            "job_title": "Software Engineer",
            "employment_type": "full_time",
            "is_current": True,
            "achievements": ["Reduced latency by 40%", "Led a team"],
        },
    )
    assert created.status_code == 201, created.text
    experience_id = created.json()["id"]
    assert created.json()["achievements"] == ["Reduced latency by 40%", "Led a team"]

    patched = career_client.patch(
        f"/api/v1/experience/{experience_id}", json={"job_title": "Senior Engineer"}
    )
    assert patched.status_code == 200
    assert patched.json()["job_title"] == "Senior Engineer"

    auth_as("firebase-user-2", "two@example.com")
    assert career_client.get(f"/api/v1/experience/{experience_id}").status_code == 404
    assert career_client.delete(f"/api/v1/experience/{experience_id}").status_code == 404

    auth_as("firebase-user-1", "person@example.com")
    assert career_client.delete(f"/api/v1/experience/{experience_id}").status_code == 204


def test_project_crud_and_validation(career_client, auth_as):
    created = career_client.post(
        "/api/v1/projects",
        json={
            "name": "RezJd",
            "description": "Resume builder",
            "technologies": ["React", "FastAPI"],
            "repository_url": "github.com/example/rezjd",
            "achievements": ["Launched"],
        },
    )
    assert created.status_code == 201, created.text
    project_id = created.json()["id"]
    assert created.json()["technologies"] == ["React", "FastAPI"]

    invalid = career_client.patch(
        f"/api/v1/projects/{project_id}",
        json={"start_date": "2024-01-01", "end_date": "2023-01-01"},
    )
    assert invalid.status_code == 422

    listed = career_client.get("/api/v1/projects")
    assert len(listed.json()) == 1

    auth_as("firebase-user-2", "two@example.com")
    assert career_client.get(f"/api/v1/projects/{project_id}").status_code == 404
    assert career_client.patch(
        f"/api/v1/projects/{project_id}", json={"name": "Stolen"}
    ).status_code == 404

    auth_as("firebase-user-1", "person@example.com")
    assert career_client.delete(f"/api/v1/projects/{project_id}").status_code == 204


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
def test_skill_normalization_and_duplicate_handling(career_client, career_engine, auth_as):
    assert normalize_skill_name("  Python   Programming ") == "python programming"

    created = career_client.post(
        "/api/v1/profile/me/skills",
        json={
            "name": "Python",
            "category": "Programming",
            "proficiency_level": "advanced",
            "years_of_experience": 4,
        },
    )
    assert created.status_code == 201, created.text
    link_id = created.json()["id"]

    duplicate = career_client.post(
        "/api/v1/profile/me/skills", json={"name": "  python "}
    )
    assert duplicate.status_code == 409

    listed = career_client.get("/api/v1/profile/me/skills")
    assert len(listed.json()) == 1
    assert listed.json()[0]["skill"]["name"] == "Python"

    catalog = career_client.get("/api/v1/skills", params={"q": "pyth"})
    assert len(catalog.json()) == 1
    assert _count(career_engine, UserSkill) == 1

    patched = career_client.patch(
        f"/api/v1/profile/me/skills/{link_id}", json={"proficiency_level": "expert"}
    )
    assert patched.status_code == 200
    assert patched.json()["proficiency_level"] == "expert"

    auth_as("firebase-user-2", "two@example.com")
    assert career_client.patch(
        f"/api/v1/profile/me/skills/{link_id}", json={"proficiency_level": "beginner"}
    ).status_code == 404
    assert career_client.delete(
        f"/api/v1/profile/me/skills/{link_id}"
    ).status_code == 404

    auth_as("firebase-user-1", "person@example.com")
    assert career_client.delete(f"/api/v1/profile/me/skills/{link_id}").status_code == 204
    assert career_client.get("/api/v1/profile/me/skills").json() == []


# ---------------------------------------------------------------------------
# Resume generation persistence and library
# ---------------------------------------------------------------------------
@pytest.fixture()
def generated(monkeypatch):
    import app.routers.resume as resume_router

    monkeypatch.setattr(
        resume_router, "generate_latex_resume", lambda *args, **kwargs: "\\begin{document}ok\\end{document}"
    )
    monkeypatch.setattr(
        resume_router,
        "calculate_updated_scores",
        lambda *args, **kwargs: {
            "updated_ats_score": 88,
            "updated_match_score": 91,
        },
    )


def _generate(client, **overrides):
    body = {
        "resume_text": "Ada Lovelace resume",
        "jd_text": "Backend engineer role",
        "accepted_suggestions": [],
        "template_id": "professional",
        "resume_title": "Backend Resume",
        "target_role": "Backend Engineer",
        "target_company": "Acme",
        "source_resume_filename": "../../secret/resume.pdf",
    }
    body.update(overrides)
    uid = main.app.dependency_overrides[get_current_user]().uid
    body["operation_id"] = seed_analysis(
        uid, f"op_{uuid.uuid4().hex}", body["resume_text"], body["jd_text"]
    )
    return client.post("/resume/generate", json=body)


def test_generation_persists_resume_and_versions(career_client, career_engine, generated):
    response = _generate(career_client)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["persistence_warning"] is None
    assert body["resume_id"]
    assert body["version_number"] == 1

    resume_id = body["resume_id"]
    library = career_client.get("/api/v1/resumes")
    assert library.status_code == 200
    assert len(library.json()) == 1
    assert library.json()[0]["title"] == "Backend Resume"
    assert library.json()[0]["version_count"] == 1

    detail = career_client.get(f"/api/v1/resumes/{resume_id}")
    assert detail.status_code == 200
    assert detail.json()["source_resume_filename"] == "resume.pdf"
    assert detail.json()["job_description"] == "Backend engineer role"

    versions = career_client.get(f"/api/v1/resumes/{resume_id}/versions")
    assert versions.status_code == 200
    assert len(versions.json()) == 1
    assert versions.json()[0]["version_number"] == 1
    version_id = versions.json()[0]["id"]

    full = career_client.get(f"/api/v1/resumes/{resume_id}/versions/{version_id}")
    assert full.status_code == 200
    assert "\\begin{document}" in full.json()["latex_source"]
    assert full.json()["ats_score"] == 88
    assert full.json()["content_snapshot"]["target_pages"] is None

    second = _generate(career_client, resume_id=resume_id)
    assert second.status_code == 200
    assert second.json()["resume_id"] == resume_id
    assert second.json()["version_number"] == 2

    assert _count(career_engine, Resume) == 1
    assert _count(career_engine, ResumeVersion) == 2


def test_generation_without_database_still_succeeds(client, auth_as, generated):
    auth_as("firebase-user-no-db", "no-db@example.com")
    response = _generate(client)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["latex_source"]
    assert body["resume_id"] is None
    assert body["persistence_warning"]


def test_generation_survives_persistence_failure(
    career_client, generated, monkeypatch
):
    import app.routers.resume as resume_router

    def boom(*args, **kwargs):
        raise RuntimeError("database went away")

    monkeypatch.setattr(resume_router, "persist_generated_resume", boom)
    response = _generate(career_client)
    assert response.status_code == 200, response.text
    assert response.json()["latex_source"]
    assert "could not be saved" in response.json()["persistence_warning"]


def test_generation_with_foreign_resume_id_does_not_leak_or_overwrite(
    career_client, career_engine, generated, auth_as
):
    first = _generate(career_client)
    foreign_resume_id = first.json()["resume_id"]

    auth_as("firebase-user-2", "two@example.com")
    response = _generate(career_client, resume_id=foreign_resume_id)
    assert response.status_code == 200
    assert response.json()["resume_id"] is None
    assert "not found" in response.json()["persistence_warning"].lower()
    assert career_client.get("/api/v1/resumes").json() == []
    assert career_client.get(
        f"/api/v1/resumes/{foreign_resume_id}/versions"
    ).status_code == 404

    assert _count(career_engine, Resume) == 1
    assert _count(career_engine, ResumeVersion) == 1


def test_resume_library_ownership_and_missing_records(career_client, generated, auth_as):
    created = _generate(career_client)
    resume_id = created.json()["resume_id"]
    version_id = created.json()["resume_version_id"]

    auth_as("firebase-user-2", "two@example.com")
    assert career_client.get(f"/api/v1/resumes/{resume_id}").status_code == 404
    assert career_client.get(
        f"/api/v1/resumes/{resume_id}/versions"
    ).status_code == 404
    assert career_client.get(
        f"/api/v1/resumes/{resume_id}/versions/{version_id}"
    ).status_code == 404


def test_resume_library_pagination_validation(career_client, generated):
    _generate(career_client)
    assert career_client.get("/api/v1/resumes", params={"limit": 0}).status_code == 422
    assert career_client.get(
        "/api/v1/resumes", params={"limit": 1, "offset": 0}
    ).status_code == 200


def test_version_number_unique_constraint(career_engine, career_client, generated):
    created = _generate(career_client)
    resume_id = uuid.UUID(created.json()["resume_id"])

    with _session(career_engine) as db:
        user = db.query(User).one()
        resume = db.get(Resume, resume_id)
        assert resume is not None
        # The database itself must reject duplicate version numbers even if
        # application logic is bypassed.
        db.add(
            ResumeVersion(
                resume_id=resume.id,
                user_id=user.id,
                version_number=1,
                generation_status="succeeded",
            )
        )
        with pytest.raises(Exception):
            db.flush()
        db.rollback()


def test_user_has_no_access_to_other_users_skill_links(career_client, auth_as):
    created = career_client.post(
        "/api/v1/profile/me/skills", json={"name": "Go"}
    )
    link_id = created.json()["id"]

    auth_as("firebase-user-2", "two@example.com")
    assert career_client.get("/api/v1/profile/me/skills").json() == []
    assert career_client.delete(
        f"/api/v1/profile/me/skills/{link_id}"
    ).status_code == 404


def test_workspace_database_error_handler_is_sanitized(
    client, career_engine, auth_as, monkeypatch
):
    auth_as("firebase-user-error", "error@example.com")

    def boom(*args, **kwargs):
        raise RuntimeError("postgres://user:secret@host/db")

    # RuntimeError is an unexpected error: the sanitized 500 middleware must
    # not echo the message. (DatabaseUnavailable/SQLAlchemyError return 503.)
    monkeypatch.setattr("app.routers.career.profile_completion", boom)
    response = client.get("/api/v1/profile/me/completion")
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "secret" not in response.text.lower()


def test_testclient_uses_same_engine_for_all_requests(career_client):
    created = career_client.post(
        "/api/v1/projects", json={"name": "One"}
    )
    assert created.status_code == 201
    assert career_client.get("/api/v1/projects").json()[0]["name"] == "One"
    assert isinstance(career_client, TestClient)

