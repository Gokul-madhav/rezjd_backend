"""Firebase Admin initialization.

A single Admin app is shared by token verification and all Realtime Database
writes.  Initialization is lazy so the API can boot without credentials; every
protected call fails closed if the SDK/credentials are unavailable.
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Any

from app import config

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_app: Any = None
_init_error: Exception | None = None
_initialized = False


class FirebaseUnavailable(RuntimeError):
    """Raised when Firebase Admin cannot be used for a protected operation."""


def _build_credential():
    import firebase_admin
    from firebase_admin import credentials

    if config.FIREBASE_SERVICE_ACCOUNT_JSON:
        try:
            info = json.loads(config.FIREBASE_SERVICE_ACCOUNT_JSON)
        except json.JSONDecodeError as exc:
            raise FirebaseUnavailable("Firebase service account JSON is malformed") from exc
        return credentials.Certificate(info)

    if config.FIREBASE_SERVICE_ACCOUNT_FILE:
        try:
            return credentials.Certificate(config.FIREBASE_SERVICE_ACCOUNT_FILE)
        except (OSError, ValueError) as exc:
            raise FirebaseUnavailable(
                "Firebase service account file is missing or invalid"
            ) from exc

    # Application Default Credentials (GOOGLE_APPLICATION_CREDENTIALS, workload
    # identity, etc.).  This is the preferred production path.
    try:
        return credentials.ApplicationDefault()
    except Exception as exc:  # pragma: no cover - depends on host environment
        raise FirebaseUnavailable("Firebase Admin credentials are not configured") from exc


def get_app() -> Any:
    """Return the initialized Firebase Admin app or raise FirebaseUnavailable."""
    global _app, _init_error, _initialized

    if _app is not None:
        return _app

    with _lock:
        if _app is not None:
            return _app
        if _initialized and _init_error is not None:
            raise FirebaseUnavailable(str(_init_error))

        try:
            import firebase_admin
        except Exception as exc:  # pragma: no cover - import guard
            _initialized = True
            _init_error = FirebaseUnavailable(
                "firebase-admin is not installed; protected endpoints are disabled"
            )
            raise _init_error from exc

        credential = _build_credential()
        options: dict[str, Any] = {}
        if config.FIREBASE_PROJECT_ID:
            options["projectId"] = config.FIREBASE_PROJECT_ID
        if config.FIREBASE_DATABASE_URL:
            options["databaseURL"] = config.FIREBASE_DATABASE_URL

        try:
            # Reuse a default app created elsewhere (e.g. by a test harness).
            try:
                _app = firebase_admin.get_app()
            except ValueError:
                _app = firebase_admin.initialize_app(credential, options)
        except Exception as exc:  # pragma: no cover - depends on credentials
            _initialized = True
            _init_error = FirebaseUnavailable("Firebase Admin initialization failed")
            logger.exception("Firebase Admin initialization failed")
            raise _init_error from exc

        _initialized = True
        _init_error = None
        logger.info("Firebase Admin initialized")
        return _app


def get_db():
    """Return the firebase_admin.db module for the initialized app."""
    get_app()
    try:
        from firebase_admin import db
    except Exception as exc:  # pragma: no cover
        raise FirebaseUnavailable("Firebase Realtime Database support is unavailable") from exc
    if not config.FIREBASE_DATABASE_URL:
        raise FirebaseUnavailable("FIREBASE_DATABASE_URL is not configured")
    return db


def get_reference(path: str):
    return get_db().reference(path)


def reset_for_tests() -> None:
    """Test helper: forget the cached app/error (does not delete the app)."""
    global _app, _init_error, _initialized
    with _lock:
        _app = None
        _init_error = None
        _initialized = False
