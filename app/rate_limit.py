"""Small in-process rate limiter.

This is intentionally dependency-free and good enough for a single Render
instance.  Multi-instance deployments need a shared limiter (Redis) in a later
phase; that limitation is documented in docs/PHASE0_SECURITY.md.
"""
from __future__ import annotations

import ipaddress
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Callable

from fastapi import Depends, HTTPException, Request, status

from app import config
from app.auth import AuthUser, get_current_user

_lock = threading.Lock()
_buckets: dict[tuple[str, str], deque[float]] = {}
_last_sweep = 0.0
# Counts for the current UTC day only; addresses are never written to disk.
_daily_date = ""
_daily: dict[tuple[str, str], int] = {}
_WINDOW_SECONDS = 60.0
_SWEEP_INTERVAL = 300.0


def _client_ip(request: Request) -> str:
    # Only use the socket peer.  Forwarded headers are spoofable unless a
    # trusted proxy is explicitly configured, so they are not used here.
    return request.client.host if request.client else "unknown"


def _sweep(now: float) -> None:
    global _last_sweep
    if now - _last_sweep < _SWEEP_INTERVAL:
        return
    _last_sweep = now
    stale_before = now - _WINDOW_SECONDS
    for key in list(_buckets):
        bucket = _buckets[key]
        while bucket and bucket[0] < stale_before:
            bucket.popleft()
        if not bucket:
            _buckets.pop(key, None)


def check(scope: str, identity: str, limit_per_minute: int) -> None:
    if not config.RATE_LIMIT_ENABLED:
        return
    now = time.monotonic()
    with _lock:
        _sweep(now)
        bucket = _buckets.setdefault((scope, identity), deque())
        cutoff = now - _WINDOW_SECONDS
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit_per_minute:
            retry_after = max(1, int(_WINDOW_SECONDS - (now - bucket[0])))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


def public_rate_limit(scope: str, limit_per_minute: int) -> Callable:
    def dependency(request: Request) -> None:
        check(scope, _client_ip(request), limit_per_minute)

    return dependency


def _visitor(request: Request) -> str:
    """Client address, with IPv6 grouped by /64 (one connection owns a whole /64)."""
    ip = _client_ip(request)
    try:
        if ipaddress.ip_address(ip).version == 6:
            return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    except ValueError:
        pass
    return ip


def public_daily_limit(scope: str, limit_per_day: int) -> Callable:
    """Per-visitor limit for one UTC day.  A restart resets the counts."""

    def dependency(request: Request) -> None:
        global _daily_date
        if not config.RATE_LIMIT_ENABLED:
            return
        today = datetime.now(timezone.utc).date().isoformat()
        key = (scope, _visitor(request))
        with _lock:
            if _daily_date != today:
                _daily_date = today
                _daily.clear()
            if _daily.get(key, 0) >= limit_per_day:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="You have reached today's limit. Please come back tomorrow.",
                )
            _daily[key] = _daily.get(key, 0) + 1

    return dependency


def user_rate_limit(scope: str, limit_per_minute: int) -> Callable:
    def dependency(request: Request, user: AuthUser = Depends(get_current_user)) -> None:
        check(scope, user.uid, limit_per_minute)

    return dependency


def reset_for_tests() -> None:
    global _last_sweep
    with _lock:
        _buckets.clear()
        _daily.clear()
        _last_sweep = 0.0
