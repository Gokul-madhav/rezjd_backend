"""Shared FastAPI dependencies."""
from __future__ import annotations

import logging
from typing import Iterator, Optional

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth import AuthUser, get_current_user
from app.db.models import User
from app.db.session import DatabaseUnavailable, get_session_factory
from app.services.store import AppStore, get_store

logger = logging.getLogger(__name__)


def get_store_dep() -> AppStore:
    """Dependency wrapper so tests can override the billing store."""
    return get_store()


def get_db() -> Iterator[Session]:
    """Yield a SQLAlchemy session for Career Workspace endpoints.

    Raises :class:`DatabaseUnavailable` (mapped to a 503 by the application
    exception handler) when PostgreSQL is not configured.  The rest of the API
    is unaffected.
    """
    factory = get_session_factory()
    session = factory()
    try:
        yield session
    finally:
        session.close()


def get_optional_db() -> Iterator[Optional[Session]]:
    """Yield a session, or ``None`` when the database is not configured.

    Used by the existing resume-generation endpoint: a missing database must
    never break resume generation or trigger a paid retry.
    """
    try:
        factory = get_session_factory()
    except DatabaseUnavailable:
        yield None
        return
    session = factory()
    try:
        yield session
    finally:
        session.close()


def get_or_create_db_user(db: Session, auth_user: AuthUser) -> User:
    """Idempotently resolve the application user for a verified Firebase UID.

    The unique constraint on ``users.firebase_uid`` is the concurrency guard:
    if two first requests race, one insert wins and the other re-reads the row.
    Email is refreshed when Firebase reports a new verified value; it is never
    used as the identity key.
    """
    user = db.scalar(select(User).where(User.firebase_uid == auth_user.uid))
    created = user is None
    if user is None:
        candidate = User(
            firebase_uid=auth_user.uid,
            email=auth_user.email,
            display_name=_display_name(auth_user),
        )
        try:
            with db.begin_nested():
                db.add(candidate)
                db.flush()
            user = candidate
        except IntegrityError:
            # Another request created the row between SELECT and INSERT.
            try:
                db.expunge(candidate)
            except Exception:
                pass
            user = db.scalar(select(User).where(User.firebase_uid == auth_user.uid))
            if user is None:
                raise DatabaseUnavailable("Could not create the user record.")

    updated = False
    if auth_user.email and user.email != auth_user.email:
        user.email = auth_user.email
        updated = True
    name = _display_name(auth_user)
    if name and user.display_name != name:
        user.display_name = name
        updated = True

    # Nearly every request ends here. A commit would cost three more round
    # trips to the database: the commit, then opening the next transaction.
    if not (created or updated):
        return user

    try:
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to persist the application user record")
        raise DatabaseUnavailable("Could not persist the user record.") from None

    if updated:
        db.refresh(user)
    return user


def _display_name(auth_user: AuthUser) -> Optional[str]:
    raw = auth_user.claims.get("name")
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned:
            return cleaned[:200]
    return None


def get_current_db_user(
    auth_user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> User:
    """Authenticated application user for all Career Workspace endpoints.

    Identity always comes from the verified Firebase token; no request body or
    path parameter may select a different user.
    """
    return get_or_create_db_user(db, auth_user)
