"""API docs in production: off by default, and only ever behind a password."""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import config, rate_limit
from app.docs_access import install_protected_docs

PASSWORD = "a-long-test-password"
PATHS = ["/docs", "/openapi.json"]


@pytest.fixture
def production(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "ENABLE_DOCS", True)
    monkeypatch.setattr(config, "DOCS_USERNAME", "docs")
    monkeypatch.setattr(config, "DOCS_PASSWORD", PASSWORD)
    monkeypatch.setattr(config, "RATE_LIMIT_ENABLED", True)
    rate_limit.reset_for_tests()
    yield monkeypatch
    rate_limit.reset_for_tests()


def build() -> TestClient:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    install_protected_docs(app)
    return TestClient(app)


@pytest.mark.parametrize("path", PATHS)
def test_the_right_password_opens_the_docs(production, path):
    assert build().get(path, auth=("docs", PASSWORD)).status_code == 200


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("auth", [None, ("docs", "wrong"), ("someone", PASSWORD), ("docs", "")])
def test_anything_else_is_refused(production, path, auth):
    response = build().get(path, auth=auth)
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Basic")


@pytest.mark.parametrize("name,value", [
    ("ENABLE_DOCS", False), ("DOCS_PASSWORD", ""), ("DOCS_PASSWORD", "short"),
])
@pytest.mark.parametrize("path", PATHS)
def test_docs_stay_off_without_the_switch_and_a_long_password(production, name, value, path):
    production.setattr(config, name, value)
    assert build().get(path, auth=("docs", value or PASSWORD)).status_code == 404


def test_guessing_is_rate_limited(production):
    client = build()
    codes = [client.get("/docs", auth=("docs", f"guess-{n}")).status_code for n in range(21)]
    assert codes[:20] == [401] * 20 and codes[20] == 429
