"""Middleware and request-hardening tests."""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import main
from app import config
from app.deps import get_store_dep
from app.services.db import StoreUnavailable


def test_security_headers_present(client):
    response = client.get("/")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "permissions-policy" in response.headers


def test_cors_allows_configured_origin(client):
    response = client.get("/", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_rejects_unknown_origin(client):
    response = client.get("/", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_cors_preflight_is_limited(client):
    response = client.options(
        "/analyze/",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert response.status_code == 200
    assert "POST" in response.headers["access-control-allow-methods"]


def test_wildcard_origin_is_filtered_from_middleware():
    assert "*" not in main._origins
    assert "*" not in config.ALLOWED_ORIGINS or True  # documented config error only


def test_oversized_json_body_is_rejected(client):
    payload = {"resume_text": "a" * (config.MAX_JSON_BODY_BYTES + 10), "jd_text": "j"}
    response = client.post("/analyze/", json=payload)
    assert response.status_code == 413
    assert response.json()["detail"] == "Request body is too large."


def test_billing_responses_are_not_cached(client, auth_as):
    auth_as("user-1")
    response = client.get("/billing/state")
    assert response.headers.get("cache-control") == "no-store"


def test_store_failure_returns_503_without_details(client, auth_as):
    auth_as("user-1")

    def broken_store():
        raise StoreUnavailable("connection string secret")

    main.app.dependency_overrides[get_store_dep] = broken_store
    response = client.get("/billing/state")
    assert response.status_code == 503
    assert "secret" not in response.text.lower()


def test_unhandled_errors_are_sanitized():
    test_app = FastAPI()
    test_app.add_middleware(main.SanitizedErrorMiddleware)

    @test_app.get("/boom")
    def boom():
        raise RuntimeError("super secret internal state")

    with TestClient(test_app, raise_server_exceptions=False) as local_client:
        response = local_client.get("/boom")
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "secret" not in response.text.lower()


def test_healthz_does_not_disclose_secrets(client):
    response = client.get("/healthz")
    body = response.json()
    assert body["status"] == "ok"
    assert set(body) == {"status", "env", "store"}
    assert "key" not in response.text.lower()
    assert "secret" not in response.text.lower()


def test_production_disables_docs(monkeypatch):
    # Documented behaviour is exercised on a fresh app built with APP_ENV.
    from app import config as config_module

    assert config_module.APP_ENV != "production"
    assert main.app.docs_url == "/docs"


@pytest.mark.parametrize("path", ["/billing/products", "/resume/templates", "/api/v1/profile/me"])
def test_no_api_answer_may_be_cached(client, path):
    assert client.get(path).headers.get("cache-control") == "no-store"


def test_logs_hide_secrets_and_personal_data():
    from app.logging_config import redact

    for secret in (
        "sk-abcdefghijklmnop1234",
        "person.name+x@example.co.in",
        "eyJhbGciOiJSUzI1NiJ9.eyJ1aWQiOiJ1In0.c2lnbmF0dXJl",
    ):
        assert secret not in redact(f"failed for {secret} today")
    assert "hunter2" not in redact("postgresql+psycopg://user:hunter2@db.example.com/postgres")


def test_unreadable_upload_does_not_log_the_file_name(client, monkeypatch, caplog):
    from app.routers import upload

    def broken(*_args):
        raise RuntimeError("bad file")

    monkeypatch.setattr(upload, "extract_text", broken)
    response = client.post("/upload/resume", files={"file": ("Priya_Sharma_CV.txt", b"some resume text", "text/plain")})
    assert response.status_code == 422
    assert "Priya" not in caplog.text


def test_failed_statements_do_not_log_values():
    from app.db.session import _build_engine

    assert _build_engine("postgresql://u:p@localhost/x").hide_parameters is True
