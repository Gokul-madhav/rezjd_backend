"""Shared pytest fixtures.

The suite runs entirely against the in-memory persistence adapter and never
talks to Firebase, Razorpay or OpenAI. Environment variables are set before
``main`` is imported so configuration is deterministic even when the developer
has a local ``.env`` file.
"""
from __future__ import annotations

import os

# Must run before `import main` / `import app.config`.
os.environ["REZJD_ENV"] = "local"
os.environ["REZJD_STORE"] = "memory"
os.environ["APP_ENV"] = "development"
os.environ["RATE_LIMIT_ENABLED"] = "false"
os.environ["OPENAI_API_KEY"] = ""
os.environ["RAZORPAY_KEY_ID"] = "rzp_test_key"
os.environ["RAZORPAY_KEY_SECRET"] = "test_secret"
os.environ["RAZORPAY_WEBHOOK_SECRET"] = "test_webhook_secret"
os.environ["FIREBASE_DATABASE_URL"] = ""
os.environ["ADMIN_UIDS"] = ""
os.environ["ADMIN_EMAILS"] = ""
os.environ["DATABASE_URL"] = ""
os.environ["JOB_INGESTION_MIN_INTERVAL_SECONDS"] = "0"  # no per-host pacing in unit tests
os.environ["CAREER_BROWSER_RENDERING"] = "false"  # never launch Chromium in unit tests
# Never let a developer's real R2 credentials leak into the test environment
# (R2_ENABLED would flip true and _client() would try to import boto3/hit the
# network); tests exercise storage.py via monkeypatch instead.
os.environ["R2_ACCOUNT_ID"] = ""
os.environ["R2_ACCESS_KEY_ID"] = ""
os.environ["R2_SECRET_ACCESS_KEY"] = ""
os.environ["R2_BUCKET"] = ""
os.environ["R2_ENDPOINT_URL"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from app import rate_limit  # noqa: E402
from app.auth import AuthUser, get_current_user  # noqa: E402
from app.services import gpt_service, payments  # noqa: E402
from app.services.db import get_database, reset_memory_store_for_tests  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state():
    """Give every test a fresh in-memory database and limiter buckets."""
    reset_memory_store_for_tests()
    rate_limit.reset_for_tests()
    payments.reset_for_tests()
    gpt_service.client = None
    yield
    main.app.dependency_overrides.clear()
    reset_memory_store_for_tests()
    rate_limit.reset_for_tests()


@pytest.fixture()
def client():
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture()
def auth_as(client):
    """Authenticate requests as a fixed user (optionally an admin)."""

    def _set(
        uid: str = "user-1",
        email: str = "user@example.com",
        admin: bool = False,
        email_verified: bool = True,
    ):
        user = AuthUser(
            uid=uid, email=email, admin=admin, email_verified=email_verified
        )
        main.app.dependency_overrides[get_current_user] = lambda: user
        return user

    return _set


@pytest.fixture()
def db():
    return get_database()


def seed_user(uid: str, credits: int = 0, **extra) -> None:
    node = {"credits": credits, **extra}
    get_database().set(f"users/{uid}", node)


def seed_analysis(uid: str, operation_id: str, resume_text: str, jd_text: str) -> str:
    """Record a paid, completed analysis so its follow-up steps are allowed."""
    from app.services.store import AppStore, input_fingerprint

    user = get_database().get(f"users/{uid}") or {}
    get_database().update(f"users/{uid}", {"credits": user.get("credits", 0) + 1})
    store = AppStore()
    store.begin_operation(
        uid, operation_id, metadata={"input": input_fingerprint(resume_text, jd_text)}
    )
    store.complete_operation(uid, operation_id, {})
    return operation_id


@pytest.fixture()
def sql_engine():
    """Isolated in-memory SQLite bound to the app's session layer."""
    from sqlalchemy import create_engine, event
    from sqlalchemy.pool import StaticPool

    from app.db import Base
    from app.db.session import configure_test_engine, reset_test_engine

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    # SQLite does not enforce FK constraints (ON DELETE CASCADE etc.) unless
    # this pragma is set per-connection - without it, tests would pass even
    # if a cascade only worked by accident on PostgreSQL's different default.
    event.listen(engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(engine)
    configure_test_engine(engine)
    try:
        yield engine
    finally:
        reset_test_engine()
        engine.dispose()


@pytest.fixture()
def db_session(sql_engine):
    from sqlalchemy.orm import sessionmaker

    session = sessionmaker(bind=sql_engine, autoflush=False, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()
