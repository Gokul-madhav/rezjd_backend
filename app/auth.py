"""Firebase ID-token authentication and administrator authorization.

Identity is always derived from a Firebase-verified token.  UIDs supplied in a
request body or URL are never treated as proof of ownership.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app import config
from app.services.firebase import FirebaseUnavailable, get_app

logger = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False)

# A valid token stays usable for up to an hour after its account is disabled,
# deleted or signed out everywhere. Firebase is asked again at this interval.
REVOCATION_CHECK_SECONDS = 300.0
_revocation_lock = threading.Lock()
_revocation_checked: dict[tuple[str, int], float] = {}


@dataclass(frozen=True)
class AuthUser:
    uid: str
    email: Optional[str] = None
    email_verified: bool = False
    admin: bool = False
    claims: dict[str, Any] = field(default_factory=dict)


def _is_admin(uid: str, email: Optional[str], claims: dict[str, Any]) -> bool:
    if uid in config.ADMIN_UIDS:
        return True
    # An email allowlist entry is only trusted when Firebase reports the
    # address as verified.  Without this check, anyone could sign up with an
    # allowlisted address they do not own and inherit admin access.
    if (
        email
        and claims.get("email_verified") is True
        and email.lower() in config.ADMIN_EMAILS
    ):
        return True
    # Custom claims can only be set with the Admin SDK, so this is a trusted
    # server-side role source too.
    return claims.get("admin") is True


def _unauthorized(detail: str = "Authentication required.") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def verify_firebase_token(token: str) -> dict[str, Any]:
    """Verify a Firebase ID token with the official Admin SDK.

    The SDK validates signature, expiration, issuer and audience against the
    configured project.  All failures are surfaced as a generic 401.
    """
    if not token or len(token) > 8192:
        raise _unauthorized("Invalid authentication token.")

    try:
        app = get_app()
    except FirebaseUnavailable as exc:
        logger.error("Token verification unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is temporarily unavailable.",
        ) from exc

    try:
        from firebase_admin import auth as firebase_auth
        claims = firebase_auth.verify_id_token(token, app=app, check_revoked=False)
    except Exception as exc:
        # Do not log the token or full exception payload.
        logger.info("Rejected Firebase ID token (%s)", type(exc).__name__)
        raise _unauthorized("Invalid or expired authentication token.") from exc

    # Enforce a maximum session length measured from the original sign-in.
    # `auth_time` is preserved across ID-token refreshes, so a refreshed token
    # cannot keep a stale login alive.
    auth_time = claims.get("auth_time")
    if not isinstance(auth_time, (int, float)) or (
        time.time() - auth_time > config.SESSION_MAX_AGE_SECONDS
    ):
        raise _unauthorized("Your session has expired. Please sign in again.")
    return claims


def ensure_not_revoked(token: str, claims: dict[str, Any], *, strict: bool) -> None:
    """Refuse tokens of disabled, deleted or signed-out accounts.

    The result is remembered briefly because this needs a call to Firebase. If
    Firebase cannot answer, ordinary users continue on their already verified
    token; administrators (``strict``) are refused until it can.
    """
    uid = str(claims.get("uid") or claims.get("sub") or "")
    key = (uid, int(claims.get("auth_time") or 0))
    now = time.monotonic()
    with _revocation_lock:
        checked = _revocation_checked.get(key)
        if checked is not None and now - checked < REVOCATION_CHECK_SECONDS:
            return
    from firebase_admin import auth as firebase_auth
    try:
        firebase_auth.verify_id_token(token, app=get_app(), check_revoked=True)
    except (
        firebase_auth.InvalidIdTokenError,  # includes revoked tokens
        firebase_auth.UserDisabledError,
        firebase_auth.UserNotFoundError,
    ) as exc:
        logger.info("Rejected revoked session (%s)", type(exc).__name__)
        raise _unauthorized("Your session has expired. Please sign in again.") from exc
    except Exception as exc:
        logger.warning("Account status check unavailable (%s)", type(exc).__name__)
        if strict:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication service is temporarily unavailable.",
            ) from exc
        return
    with _revocation_lock:
        if len(_revocation_checked) > 10_000:
            _revocation_checked.clear()
        _revocation_checked[key] = now


def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> AuthUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()

    claims = verify_firebase_token(credentials.credentials)
    uid = claims.get("uid") or claims.get("user_id") or claims.get("sub")
    if not uid or not isinstance(uid, str):
        raise _unauthorized("Invalid authentication token.")

    email = claims.get("email")
    email_verified = bool(claims.get("email_verified", False))
    admin = _is_admin(uid, email if isinstance(email, str) else None, claims)
    ensure_not_revoked(credentials.credentials, claims, strict=admin)

    # Available to route handlers without re-parsing the token.
    request.state.uid = uid
    request.state.is_admin = admin

    return AuthUser(
        uid=uid,
        email=email if isinstance(email, str) else None,
        email_verified=email_verified,
        admin=admin,
        claims=claims,
    )


def require_admin(user: AuthUser = Depends(get_current_user)) -> AuthUser:
    # Re-check the server-side allowlist/claim in addition to the flag resolved
    # by get_current_user: authorization must never depend on a single boolean
    # copied onto an object.
    if not (
        user.admin
        or _is_admin(user.uid, user.email, user.claims)
    ):
        # Authenticated but not authorized.  Do not reveal admin configuration.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator access required.",
        )
    return user
