"""Small HTTP helper for connectors: timeouts, bounded retries, rate limits.

* Only GET requests to http(s) URLs.
* Retries 429/5xx and transport errors with bounded exponential backoff,
  honouring ``Retry-After`` (capped) for 429.
* Never retries other 4xx responses (bad config, forbidden, not found).
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

import httpx

from app import config

logger = logging.getLogger(__name__)

_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_BACKOFF_SECONDS = 30.0
_MAX_RESPONSE_BYTES = 25 * 1024 * 1024


class ConnectorHTTPError(RuntimeError):
    """A non-retryable or exhausted HTTP failure, with a log-safe message."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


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
) -> Any:
    if not url.lower().startswith(("https://", "http://")):
        raise ConnectorHTTPError("Refusing non-HTTP URL.")
    retries = config.JOB_INGESTION_MAX_RETRIES if max_retries is None else max_retries
    owns_client = client is None
    http = client or httpx.Client(
        timeout=timeout or config.JOB_INGESTION_TIMEOUT_SECONDS,
        headers={
            "User-Agent": config.JOB_INGESTION_USER_AGENT,
            "Accept": "application/json",
        },
        follow_redirects=True,
    )
    try:
        attempt = 0
        while True:
            attempt += 1
            try:
                response = http.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt > retries:
                    raise ConnectorHTTPError(
                        f"Network error after {attempt} attempt(s): {type(exc).__name__}"
                    ) from exc
                delay = min(2 ** (attempt - 1), _MAX_BACKOFF_SECONDS)
                logger.info("Transport error (%s); retrying in %.1fs", type(exc).__name__, delay)
                sleep(delay)
                continue

            if response.status_code in _RETRY_STATUSES:
                if attempt > retries:
                    raise ConnectorHTTPError(
                        f"HTTP {response.status_code} after {attempt} attempt(s)",
                        response.status_code,
                    )
                delay = _retry_after_seconds(response) if response.status_code == 429 else None
                delay = delay if delay is not None else min(2 ** (attempt - 1), _MAX_BACKOFF_SECONDS)
                logger.info("HTTP %s; retrying in %.1fs", response.status_code, delay)
                sleep(delay)
                continue

            if response.status_code >= 400:
                raise ConnectorHTTPError(f"HTTP {response.status_code}", response.status_code)
            if len(response.content) > _MAX_RESPONSE_BYTES:
                raise ConnectorHTTPError("Response too large.")
            try:
                return response.json()
            except ValueError as exc:
                raise ConnectorHTTPError("Response was not valid JSON.") from exc
    finally:
        if owns_client:
            http.close()
