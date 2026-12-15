"""Explicit classification of fetch outcomes and the circuit-breaker policy.

Every ingestion run ends in exactly one :class:`FailureClass`. The class -
not a free-text error - decides what happens next:

* transient problems (network, 5xx, parse) back off exponentially, bounded;
* rate limits honour ``Retry-After`` and cool down;
* access denials, bot challenges and login walls are **never retried**: the
  source is marked ``blocked`` and waits for a person. RezJd does not solve
  CAPTCHAs, spoof browser fingerprints or rotate proxies to get past them.

One blocked source never affects another source's run.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

from app import config


class FailureClass(str, Enum):
    SUCCESS = "SUCCESS"
    RATE_LIMITED = "RATE_LIMITED"
    ACCESS_DENIED = "ACCESS_DENIED"
    CHALLENGE_REQUIRED = "CHALLENGE_REQUIRED"
    AUTHENTICATION_REQUIRED = "AUTHENTICATION_REQUIRED"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    NETWORK_ERROR = "NETWORK_ERROR"
    PARSE_ERROR = "PARSE_ERROR"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


#: The site told us not to collect. Retrying is both pointless and impolite.
PERMANENT = frozenset({
    FailureClass.ACCESS_DENIED,
    FailureClass.CHALLENGE_REQUIRED,
    FailureClass.AUTHENTICATION_REQUIRED,
})
#: Needs an administrator to fix the source definition.
NEEDS_ADMIN = PERMANENT | {FailureClass.CONFIGURATION_ERROR}

# source_status values (column pre-exists; see migration 0005).
STATUS_ACTIVE = "active"
STATUS_COOLDOWN = "temporarily_unavailable"
STATUS_BLOCKED = "blocked"

_CHALLENGE = re.compile(
    r"(captcha|bot challenge|bot check|bot protection|anti-bot|cloudflare|just a moment|"
    r"cf-chl|datadome|perimeterx|aws waf|verify you are human|are you a robot)", re.IGNORECASE)
_RATE = re.compile(r"(\b429\b|rate[- ]limit)", re.IGNORECASE)
_AUTH = re.compile(r"(\b401\b|login required|sign in|authentication required|unauthori[sz]ed)", re.IGNORECASE)
_DENIED = re.compile(r"(\b403\b|refused access|access denied|forbidden|robots\.txt disallows|"
                     r"does not permit automated|access-restricted)", re.IGNORECASE)
_UNAVAILABLE = re.compile(r"(\b5\d\d\b|\b404\b|\b410\b|not found|unavailable)", re.IGNORECASE)
_NETWORK = re.compile(r"(network error|could not connect|timeout|timed out|transporterror|"
                      r"connecterror|could not be resolved|too many redirects)", re.IGNORECASE)
_PARSE = re.compile(r"(unexpected .*format|not valid json|could not find|parse|no jobs? (were )?found|"
                    r"too large)", re.IGNORECASE)


class ClassifiedError(RuntimeError):
    """An error that already knows its class (raised by the fetch layer)."""

    def __init__(self, message: str, failure_class: FailureClass, *,
                 retry_after: Optional[float] = None, status_code: Optional[int] = None):
        super().__init__(message)
        self.failure_class = failure_class
        self.retry_after = retry_after
        self.status_code = status_code


def classify_status(status_code: int, challenge: Optional[str] = None) -> FailureClass:
    """Classify an HTTP response. A detected challenge wins over the status."""
    if challenge:
        return FailureClass.CHALLENGE_REQUIRED
    if 200 <= status_code < 400:
        return FailureClass.SUCCESS
    if status_code == 429:
        return FailureClass.RATE_LIMITED
    if status_code == 401 or status_code == 407:
        return FailureClass.AUTHENTICATION_REQUIRED
    if status_code in (403, 451):
        return FailureClass.ACCESS_DENIED
    if status_code in (404, 410) or status_code >= 500:
        return FailureClass.SOURCE_UNAVAILABLE
    return FailureClass.UNKNOWN_ERROR


def classify_exception(exc: BaseException) -> FailureClass:
    """Best classification for any exception raised during a fetch."""
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        tagged = getattr(current, "failure_class", None)
        if isinstance(tagged, FailureClass):
            return tagged
        current = current.__cause__ or current.__context__

    name = type(exc).__name__
    if name == "ConnectorConfigError" or name == "UnsafeURL":
        return FailureClass.CONFIGURATION_ERROR
    return classify_message(str(exc))


def classify_message(message: str) -> FailureClass:
    """Fallback for legacy code paths that only produce a message."""
    text = message or ""
    if _CHALLENGE.search(text):
        return FailureClass.CHALLENGE_REQUIRED
    if _RATE.search(text):
        return FailureClass.RATE_LIMITED
    if _AUTH.search(text):
        return FailureClass.AUTHENTICATION_REQUIRED
    if _DENIED.search(text):
        return FailureClass.ACCESS_DENIED
    if _NETWORK.search(text):
        return FailureClass.NETWORK_ERROR
    if _UNAVAILABLE.search(text):
        return FailureClass.SOURCE_UNAVAILABLE
    if _PARSE.search(text):
        return FailureClass.PARSE_ERROR
    return FailureClass.UNKNOWN_ERROR


@dataclass(frozen=True)
class BreakerDecision:
    status: str
    cooldown: Optional[timedelta]
    needs_manual_intervention: bool


# Cooldowns. Transient failures: 15 min doubling to a 12 h cap.
_TRANSIENT_BASE = timedelta(minutes=15)
_TRANSIENT_CAP = timedelta(hours=12)
_RATE_LIMIT_MIN = timedelta(minutes=30)
_RATE_LIMIT_CAP = timedelta(hours=6)
# How long a blocked source is left alone before an admin's manual retry is
# even offered again. The scheduler never retries a blocked source on its own.
_BLOCKED_COOLDOWN = timedelta(hours=24)
#: Consecutive failures of any kind before the source is stopped for an admin.
FAILURE_LIMIT = config.JOB_SOURCE_FAILURE_LIMIT


def breaker_decision(failure_class: FailureClass, consecutive_failures: int,
                     retry_after: Optional[float] = None) -> BreakerDecision:
    """What to do with a source after a run that ended in ``failure_class``.

    ``consecutive_failures`` already includes the failure being decided.
    """
    if failure_class == FailureClass.SUCCESS:
        return BreakerDecision(STATUS_ACTIVE, None, False)
    if failure_class in PERMANENT:
        return BreakerDecision(STATUS_BLOCKED, _BLOCKED_COOLDOWN, True)
    if failure_class == FailureClass.CONFIGURATION_ERROR:
        # Retrying cannot fix a bad configuration; wait for an edit.
        return BreakerDecision(STATUS_BLOCKED, None, True)
    if failure_class == FailureClass.RATE_LIMITED:
        wait = _RATE_LIMIT_MIN * (2 ** min(max(consecutive_failures - 1, 0), 4))
        if retry_after:
            wait = max(wait, timedelta(seconds=float(retry_after)))
        stop = consecutive_failures >= FAILURE_LIMIT
        return BreakerDecision(STATUS_BLOCKED if stop else STATUS_COOLDOWN, min(wait, _RATE_LIMIT_CAP), stop)
    wait = min(_TRANSIENT_BASE * (2 ** min(max(consecutive_failures - 1, 0), 8)), _TRANSIENT_CAP)
    if consecutive_failures >= FAILURE_LIMIT:
        return BreakerDecision(STATUS_BLOCKED, wait, True)
    return BreakerDecision(STATUS_COOLDOWN, wait, False)


def in_cooldown(cooldown_until: Optional[datetime], now: datetime) -> bool:
    if cooldown_until is None:
        return False
    if cooldown_until.tzinfo is None:
        cooldown_until = cooldown_until.replace(tzinfo=now.tzinfo)
    return cooldown_until > now


HUMAN_LABELS = {
    FailureClass.SUCCESS: "Healthy",
    FailureClass.RATE_LIMITED: "Rate limited by the site",
    FailureClass.ACCESS_DENIED: "Access denied by the site",
    FailureClass.CHALLENGE_REQUIRED: "Bot challenge / CAPTCHA (not bypassed)",
    FailureClass.AUTHENTICATION_REQUIRED: "Login required",
    FailureClass.SOURCE_UNAVAILABLE: "Source unavailable",
    FailureClass.NETWORK_ERROR: "Network error",
    FailureClass.PARSE_ERROR: "Page format not understood",
    FailureClass.CONFIGURATION_ERROR: "Configuration error",
    FailureClass.UNKNOWN_ERROR: "Unknown error",
}
