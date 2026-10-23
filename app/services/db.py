"""Database abstraction used by the billing, payment and telemetry services.

Two implementations exist:

* :class:`FirebaseDatabase` -- the production path, backed by Firebase
  Realtime Database through the Admin SDK.  All mutations that touch money use
  ``Reference.transaction`` so concurrent requests cannot double-spend.
* :class:`MemoryDatabase` -- a process-local implementation used only by the
  test-suite and local development when ``REZJD_STORE=memory`` is set.

The adapter is deliberately small: the services only need get/set/update/
transaction/push.  Keeping it narrow makes the atomicity guarantees easy to
reason about.
"""
from __future__ import annotations

import copy
import threading
import uuid
from typing import Any, Callable

from app import config


class StoreUnavailable(RuntimeError):
    """Raised when the configured persistence backend cannot be used."""


class Database:
    def get(self, path: str) -> Any:  # pragma: no cover - interface
        raise NotImplementedError

    def set(self, path: str, value: Any) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def update(self, path: str, values: dict[str, Any]) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def transaction(self, path: str, update_fn: Callable[[Any], Any]) -> Any:  # pragma: no cover
        raise NotImplementedError

    def push(self, path: str, value: Any) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class FirebaseDatabase(Database):
    def __init__(self) -> None:
        # Imported lazily so importing this module never requires credentials.
        from app.services.firebase import get_reference

        self._get_reference = get_reference

    def _ref(self, path: str):
        try:
            return self._get_reference(path)
        except Exception as exc:  # FirebaseUnavailable and SDK errors
            raise StoreUnavailable("Persistence backend is unavailable.") from exc

    def get(self, path: str) -> Any:
        try:
            return self._ref(path).get()
        except StoreUnavailable:
            raise
        except Exception as exc:
            raise StoreUnavailable("Could not read application state.") from exc

    def set(self, path: str, value: Any) -> None:
        try:
            self._ref(path).set(value)
        except StoreUnavailable:
            raise
        except Exception as exc:
            raise StoreUnavailable("Could not write application state.") from exc

    def update(self, path: str, values: dict[str, Any]) -> None:
        try:
            self._ref(path).update(values)
        except StoreUnavailable:
            raise
        except Exception as exc:
            raise StoreUnavailable("Could not update application state.") from exc

    def transaction(self, path: str, update_fn: Callable[[Any], Any]) -> Any:
        try:
            return self._ref(path).transaction(update_fn)
        except StoreUnavailable:
            raise
        except Exception as exc:
            # Re-raise domain exceptions unchanged; wrap transport failures.
            if exc.__class__.__module__.startswith("app."):
                raise
            raise StoreUnavailable("State transaction failed.") from exc

    def push(self, path: str, value: Any) -> str:
        try:
            ref = self._ref(path)
            child = ref.push(value)
            return child.key
        except StoreUnavailable:
            raise
        except Exception as exc:
            raise StoreUnavailable("Could not append application state.") from exc


class MemoryDatabase(Database):
    """Thread-safe in-memory tree with copy-on-read semantics."""

    def __init__(self) -> None:
        self._root: dict[str, Any] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _parts(path: str) -> list[str]:
        return [part for part in str(path).strip("/").split("/") if part]

    def _get_in(self, parts: list[str]) -> Any:
        node: Any = self._root
        for part in parts:
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node

    def _set_in(self, parts: list[str], value: Any) -> None:
        if not parts:
            self._root = value if isinstance(value, dict) else {}
            return
        node = self._root
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        if value is None:
            node.pop(parts[-1], None)
        else:
            node[parts[-1]] = copy.deepcopy(value)

    def get(self, path: str) -> Any:
        with self._lock:
            return copy.deepcopy(self._get_in(self._parts(path)))

    def set(self, path: str, value: Any) -> None:
        with self._lock:
            self._set_in(self._parts(path), value)

    def update(self, path: str, values: dict[str, Any]) -> None:
        with self._lock:
            parts = self._parts(path)
            current = self._get_in(parts)
            if not isinstance(current, dict):
                current = {}
            merged = copy.deepcopy(current)
            for key, value in values.items():
                if value is None:
                    merged.pop(key, None)
                else:
                    merged[key] = copy.deepcopy(value)
            self._set_in(parts, merged)

    def transaction(self, path: str, update_fn: Callable[[Any], Any]) -> Any:
        with self._lock:
            parts = self._parts(path)
            current = copy.deepcopy(self._get_in(parts))
            new_value = update_fn(current)
            self._set_in(parts, new_value)
            return copy.deepcopy(new_value)

    def push(self, path: str, value: Any) -> str:
        key = uuid.uuid4().hex
        with self._lock:
            parts = self._parts(path) + [key]
            self._set_in(parts, value)
        return key

    def reset(self) -> None:
        with self._lock:
            self._root = {}


_memory_singleton: MemoryDatabase | None = None


def get_database() -> Database:
    """Return the configured database adapter.

    The in-memory backend is only honoured outside production.  In production
    a misconfigured store fails closed instead of silently losing purchases.
    """
    global _memory_singleton

    if config.STORE_BACKEND == "memory":
        if config.APP_ENV == "production":
            raise StoreUnavailable(
                "REZJD_STORE=memory is not permitted in production."
            )
        if _memory_singleton is None:
            _memory_singleton = MemoryDatabase()
        return _memory_singleton

    return FirebaseDatabase()


def reset_memory_store_for_tests() -> None:
    global _memory_singleton
    if _memory_singleton is not None:
        _memory_singleton.reset()
