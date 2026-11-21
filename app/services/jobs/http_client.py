"""HTTP helper for connectors: timeouts, bounded retries, pacing, classification.

* Only GET requests to http(s) URLs, with an honest ``User-Agent``.
* Per-host pacing: a minimum interval between requests to the same host.
* Retries 429/5xx and transport errors with bounded exponential backoff,
  honouring ``Retry-After`` (capped).
* Never retries 401/403 or an anti-bot challenge: the response is classified
  and the caller stops. Nothing is done to get around the restriction.
* Optional conditional requests (``ETag`` / ``Last-Modified``): an unchanged
  feed costs one tiny 304 response instead of a full download.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

import httpx

from app import config
from app.services.jobs.failure_classifier import ClassifiedError, FailureClass, classify_status
from app.services.jobs.safe_fetch import bot_challenge

logger = logging.getLogger(__name__)

_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_BACKOFF_SECONDS = 30.0
_MAX_RESPONSE_BYTES = 25 * 1024 * 1024

#: Returned by :func:`get_json` when the server answered 304 Not Modified.
NOT_MODIFIED = object()


class NotModified(Exception):
    """Raised by a connector's ``fetch_jobs`` when its feed answered 304."""


class ConnectorHTTPError(ClassifiedError):
    """A non-retryable or exhausted HTTP failure, with a log-safe message."""

    def __init__(self, message: str, status_code: Optional[int] = None,
                 failure_class: Optional[FailureClass] = None, retry_after: Optional[float] = None):
        if failure_class is None:
            failure_class = classify_status(status_code) if status_code else FailureClass.UNKNOWN_ERROR
        super().__init__(message, failure_class, retry_after=retry_after, status_code=status_code)


class HostPacer:
    """Process-wide minimum interval between requests to one host."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_allowed: dict[str, float] = {}

    def wait(self, url: str, min_interval: float, sleep: Callable[[float], None]) -> None:
        if min_interval <= 0:
            return
        host = (urlsplit(url).hostname or "").lower()
        with self._lock:
            now = time.monotonic()
            ready = max(now, self._next_allowed.get(host, 0.0))
            self._next_allowed[host] = ready + min_interval
        delay = ready - now
        if delay > 0:
            sleep(delay)

    def reset(self) -> None:
        with self._lock:
            self._next_allowed.clear()


pacer = HostPacer()


def _retry_after_seconds(response: httpx.Response) -> Optional[float]:
    raw = response.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return min(float(raw), _MAX_BACKOFF_SECONDS)
    except ValueError:
        return None


def get_json(
    url: str,
    *,
    params: Optional[dict[str, Any]] = None,
    client: Optional[httpx.Client] = None,
    max_retries: Optional[int] = None,
    timeout: Optional[float] = None,
    sleep: Callable[[float], None] = time.sleep,
    validators: Optional[dict[str, str]] = None,
    min_interval: Optional[float] = None,
) -> Any:
    """GET a JSON document.

    ``validators`` is an optional mutable dict holding ``etag`` and/or
    ``last_modified`` from a previous successful fetch. When given, the
    request is conditional; a 304 returns :data:`NOT_MODIFIED`, and after a
    200 the dict is updated in place with the new validators.
    """
    if not url.lower().startswith(("https://", "http://")):
        raise ConnectorHTTPError("Refusing non-HTTP URL.", failure_class=FailureClass.CONFIGURATION_ERROR)
    retries = config.JOB_INGESTION_MAX_RETRIES if max_retries is None else max_retries
    interval = config.JOB_INGESTION_MIN_INTERVAL_SECONDS if min_interval is None else min_interval
    owns_client = client is None
    http = client or httpx.Client(
        timeout=timeout or config.JOB_INGESTION_TIMEOUT_SECONDS,
        headers={
            "User-Agent": config.JOB_INGESTION_USER_AGENT,
            "Accept": "application/json",
        },
        follow_redirects=True,
    )
    conditional: dict[str, str] = {}
    if validators:
        if validators.get("etag"):
            conditional["If-None-Match"] = validators["etag"]
        if validators.get("last_modified"):
            conditional["If-Modified-Since"] = validators["last_modified"]
    try:
        attempt = 0
        while True:
            attempt += 1
            pacer.wait(url, interval, sleep)
            try:
                response = http.get(url, params=params, headers=conditional or None)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt > retries:
                    raise ConnectorHTTPError(
                        f"Network error after {attempt} attempt(s): {type(exc).__name__}",
                        failure_class=FailureClass.NETWORK_ERROR,
                    ) from exc
                delay = min(2 ** (attempt - 1), _MAX_BACKOFF_SECONDS)
                logger.info("Transport error (%s); retrying in %.1fs", type(exc).__name__, delay)
                sleep(delay)
                continue

            if response.status_code == 304 and conditional:
                return NOT_MODIFIED

            challenge = bot_challenge(response)
            if challenge:
                # An explicit "prove you are a browser" answer. Stop here.
                raise ConnectorHTTPError(
                    f"The site answered with a {challenge}; RezJd does not bypass anti-bot protection.",
                    response.status_code, FailureClass.CHALLENGE_REQUIRED,
                )

            if response.status_code in _RETRY_STATUSES:
                retry_after = _retry_after_seconds(response) if response.status_code == 429 else None
                if attempt > retries:
                    raise ConnectorHTTPError(
                        f"HTTP {response.status_code} after {attempt} attempt(s)",
                        response.status_code, retry_after=retry_after,
                    )
                delay = retry_after if retry_after is not None else min(2 ** (attempt - 1), _MAX_BACKOFF_SECONDS)
                logger.info("HTTP %s; retrying in %.1fs", response.status_code, delay)
                sleep(delay)
                continue

            if response.status_code >= 400:
                # 401/403/404 and friends are answers, not glitches: no retry.
                raise ConnectorHTTPError(f"HTTP {response.status_code}", response.status_code)
            if len(response.content) > _MAX_RESPONSE_BYTES:
                raise ConnectorHTTPError("Response too large.", failure_class=FailureClass.PARSE_ERROR)
            try:
                payload = response.json()
            except ValueError as exc:
                raise ConnectorHTTPError(
                    "Response was not valid JSON.", failure_class=FailureClass.PARSE_ERROR
                ) from exc
            if validators is not None:
                validators.clear()
                if response.headers.get("ETag"):
                    validators["etag"] = response.headers["ETag"][:300]
                if response.headers.get("Last-Modified"):
                    validators["last_modified"] = response.headers["Last-Modified"][:100]
            return payload
    finally:
        if owns_client:
            http.close()
