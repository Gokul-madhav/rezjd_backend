"""Shared FastAPI dependencies."""
from __future__ import annotations

from app.services.store import AppStore, get_store


def get_store_dep() -> AppStore:
    """Dependency wrapper so tests can override the billing store."""
    return get_store()
