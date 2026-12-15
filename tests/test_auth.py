"""Authentication and administrator authorization tests."""
from __future__ import annotations

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from starlette.requests import Request

from app import auth as auth_module
from app import config
from app.auth import AuthUser, get_current_user, require_admin, verify_firebase_token

PROTECTED = [
    ("POST", "/analyze/", {"resume_text": "r", "jd_text": "j"}),
    ("POST", "/questions/", {"gaps": ["g"], "resume_text": "r", "jd_text": "j"}),
    ("POST", "/suggestions/", {"resume_text": "r", "jd_text": "j", "qa_pairs": [{"question": "q", "answer": "a"}]}),
    ("POST", "/resume/generate", {"resume_text": "r", "jd_text": "j", "accepted_suggestions": [], "template_id": "professional"}),
    ("POST", "/resume/compile", {"latex_source": "\\begin{document}x\\end{document}"}),
    ("POST", "/payment/create-order", {"product_id": "credit_single"}),
    ("POST", "/payment/verify-payment", {"razorpay_order_id": "order_1", "razorpay_payment_id": "pay_1", "razorpay_signature": "sig"}),
    ("GET", "/billing/state", None),
    ("POST", "/billing/claim-free-credit", {}),
    ("GET", "/admin/analytics", None),
    ("POST", "/telemetry/event", {"event": "Download PDF"}),
    ("POST", "/telemetry/login", {}),
    ("POST", "/telemetry/resume", {}),
]


@pytest.mark.parametrize("method,path,body", PROTECTED)
def test_protected_endpoints_require_auth(client, method, path, body):
    response = client.request(method, path, json=body)
    assert response.status_code == 401, (path, response.text)
    assert response.headers.get("www-authenticate") == "Bearer"


def test_public_endpoints_stay_public(client):
    assert client.get("/").status_code == 200
    assert client.get("/healthz").status_code == 200
    assert client.get("/billing/products").status_code == 200
    assert client.get("/resume/templates").status_code == 200
    assert client.post("/telemetry/visit", json={"path": "/"}).status_code == 200


def _request() -> Request:
    return Request({"type": "http", "method": "GET", "path": "/", "headers": []})


def test_valid_token_builds_identity(monkeypatch):
    monkeypatch.setattr(
        auth_module,
        "verify_firebase_token",
        lambda token: {"uid": "uid-1", "email": "Person@Example.com"},
    )
    checks = []
    monkeypatch.setattr(
        auth_module, "ensure_not_revoked", lambda token, claims, strict: checks.append(strict)
    )
    user = get_current_user(
        _request(),
        HTTPAuthorizationCredentials(scheme="Bearer", credentials="token"),
    )
    assert user.uid == "uid-1"
    assert user.email == "Person@Example.com"
    assert user.admin is False
    assert checks == [False]  # the account status is checked on every request


def test_missing_credentials_are_rejected():
    with pytest.raises(HTTPException) as exc:
        get_current_user(_request(), None)
    assert exc.value.status_code == 401


def test_expired_or_invalid_token_is_401(monkeypatch):
    monkeypatch.setattr(auth_module, "get_app", lambda: object())

    def _raise(*_args, **_kwargs):
        raise ValueError("Token expired")

    monkeypatch.setattr("firebase_admin.auth.verify_id_token", _raise)
    with pytest.raises(HTTPException) as exc:
        verify_firebase_token("some.jwt.token")
    assert exc.value.status_code == 401
    assert "expired" not in exc.value.detail.lower() or "invalid" in exc.value.detail.lower()


def test_session_older_than_max_age_is_rejected(monkeypatch):
    import time as _time

    monkeypatch.setattr(auth_module, "get_app", lambda: object())
    monkeypatch.setattr(config, "SESSION_MAX_AGE_SECONDS", 3 * 60 * 60)
    stale = {"uid": "u", "auth_time": int(_time.time()) - 3 * 60 * 60 - 60}
    monkeypatch.setattr("firebase_admin.auth.verify_id_token", lambda *a, **k: stale)
    with pytest.raises(HTTPException) as exc:
        verify_firebase_token("some.jwt.token")
    assert exc.value.status_code == 401


def test_session_within_max_age_is_accepted(monkeypatch):
    import time as _time

    monkeypatch.setattr(auth_module, "get_app", lambda: object())
    monkeypatch.setattr(config, "SESSION_MAX_AGE_SECONDS", 3 * 60 * 60)
    fresh = {"uid": "u", "auth_time": int(_time.time()) - 60}
    monkeypatch.setattr("firebase_admin.auth.verify_id_token", lambda *a, **k: fresh)
    assert verify_firebase_token("some.jwt.token")["uid"] == "u"


def test_oversized_token_rejected_without_firebase():
    with pytest.raises(HTTPException) as exc:
        verify_firebase_token("a" * 9000)
    assert exc.value.status_code == 401


def test_admin_allowlist_uid(monkeypatch):
    monkeypatch.setattr(config, "ADMIN_UIDS", frozenset({"admin-uid"}))
    monkeypatch.setattr(config, "ADMIN_EMAILS", frozenset())
    assert require_admin(AuthUser(uid="admin-uid")) == AuthUser(uid="admin-uid")


def test_admin_allowlist_email(monkeypatch):
    monkeypatch.setattr(config, "ADMIN_UIDS", frozenset())
    monkeypatch.setattr(config, "ADMIN_EMAILS", frozenset({"admin@example.com"}))
    user = AuthUser(uid="u", email="ADMIN@example.com")
    assert auth_module._is_admin(user.uid, user.email, {"email_verified": True}) is True


def test_admin_allowlist_email_requires_verified_address(monkeypatch):
    monkeypatch.setattr(config, "ADMIN_UIDS", frozenset())
    monkeypatch.setattr(config, "ADMIN_EMAILS", frozenset({"admin@example.com"}))
    assert auth_module._is_admin("u", "admin@example.com", {}) is False
    assert auth_module._is_admin(
        "u", "admin@example.com", {"email_verified": False}
    ) is False


def test_admin_custom_claim(monkeypatch):
    monkeypatch.setattr(config, "ADMIN_UIDS", frozenset())
    monkeypatch.setattr(config, "ADMIN_EMAILS", frozenset())
    assert auth_module._is_admin("u", None, {"admin": True}) is True
    assert auth_module._is_admin("u", None, {"admin": "true"}) is False


def test_non_admin_gets_403(monkeypatch):
    monkeypatch.setattr(config, "ADMIN_UIDS", frozenset())
    monkeypatch.setattr(config, "ADMIN_EMAILS", frozenset())
    with pytest.raises(HTTPException) as exc:
        require_admin(AuthUser(uid="normal-user"))
    assert exc.value.status_code == 403


def test_admin_analytics_denied_for_authenticated_non_admin(client, auth_as):
    auth_as(admin=False)
    response = client.get("/admin/analytics")
    assert response.status_code == 403
    assert "analytics" not in response.json()["detail"].lower() or response.json()["detail"] == "Administrator access required."


def test_admin_analytics_allowed_for_admin(client, auth_as):
    auth_as(admin=True)
    response = client.get("/admin/analytics")
    assert response.status_code == 200
    assert set(response.json()) >= {"visits", "events", "resumes", "logins"}


# --- accounts that were disabled, deleted or signed out everywhere ----------

def _status_check(monkeypatch, outcome):
    """Make Firebase answer the account-status check with ``outcome``."""
    calls = []

    def verify(token, app=None, check_revoked=False):
        calls.append(check_revoked)
        if isinstance(outcome, Exception):
            raise outcome
        return {}

    monkeypatch.setattr(auth_module, "get_app", lambda: object())
    monkeypatch.setattr("firebase_admin.auth.verify_id_token", verify)
    monkeypatch.setattr(auth_module, "_revocation_checked", {})
    return calls


def test_disabled_and_signed_out_accounts_are_refused(monkeypatch):
    from firebase_admin import auth as firebase_auth

    for error in (
        firebase_auth.UserDisabledError("disabled"),
        firebase_auth.RevokedIdTokenError("revoked"),
        firebase_auth.UserNotFoundError("deleted"),
    ):
        _status_check(monkeypatch, error)
        with pytest.raises(HTTPException) as exc:
            auth_module.ensure_not_revoked("t", {"uid": "u", "auth_time": 1}, strict=False)
        assert exc.value.status_code == 401


def test_account_status_is_remembered_briefly(monkeypatch):
    calls = _status_check(monkeypatch, None)
    for _ in range(3):
        auth_module.ensure_not_revoked("t", {"uid": "u", "auth_time": 1}, strict=False)
    assert calls == [True]
    # A new sign-in is checked on its own.
    auth_module.ensure_not_revoked("t", {"uid": "u", "auth_time": 2}, strict=False)
    assert calls == [True, True]


def test_status_outage_blocks_admins_but_not_users(monkeypatch):
    _status_check(monkeypatch, ConnectionError("down"))
    auth_module.ensure_not_revoked("t", {"uid": "u", "auth_time": 1}, strict=False)
    with pytest.raises(HTTPException) as exc:
        auth_module.ensure_not_revoked("t", {"uid": "a", "auth_time": 1}, strict=True)
    assert exc.value.status_code == 503
