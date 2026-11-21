"""Connector contract shared by every job source.

A connector:
* validates its (non-secret) configuration,
* fetches raw postings from one permitted endpoint (handling pagination),
* normalizes each raw posting into a :class:`NormalizedJob`.

Connectors never touch the database, matching or the frontend.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Callable, Optional

import httpx

from app.services.jobs.normalization import (
    canonical_url,
    content_hash,
    extract_education,
    extract_experience_years,
    infer_seniority,
    normalize_key,
    sanitize_html,
)
from app.services.jobs.skills_vocab import extract_skills


class ConnectorConfigError(ValueError):
    """Raised for invalid source configuration (safe to show to admins)."""


class ConnectorFetchError(RuntimeError):
    """Raised when a source cannot be fetched; message is log-safe."""


class InvalidJobRecord(ValueError):
    """Raised by ``normalize_job`` for a record that must be skipped."""


@dataclass
class NormalizedJob:
    external_id: Optional[str]
    title: str
    company_name: str
    application_url: str
    description: Optional[str] = None
    description_text: Optional[str] = None
    company_website: Optional[str] = None
    company_logo_url: Optional[str] = None
    employment_type: Optional[str] = None
    employment_type_raw: Optional[str] = None
    workplace_type: str = "unknown"
    location: Optional[str] = None
    city: Optional[str] = None
    country: Optional[str] = None
    salary_min: Optional[Decimal] = None
    salary_max: Optional[Decimal] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None
    experience_min_years: Optional[int] = None
    experience_max_years: Optional[int] = None
    seniority_level: Optional[str] = None
    department: Optional[str] = None
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    education_requirements: Optional[str] = None
    posted_at: Optional[datetime] = None
    application_deadline: Optional[datetime] = None
    last_updated_at: Optional[datetime] = None
    status: str = "active"

    # Derived in ``finalize``.
    canonical_url: Optional[str] = None
    content_hash: str = ""
    normalized_company_key: str = ""
    normalized_title_key: str = ""
    normalized_location_key: str = ""

    def finalize(self) -> "NormalizedJob":
        if not self.title or not self.company_name or not self.application_url:
            raise InvalidJobRecord("Missing title, company or application URL.")
        if self.salary_min is not None and self.salary_max is not None and self.salary_max < self.salary_min:
            self.salary_min, self.salary_max = self.salary_max, self.salary_min
        if self.salary_min is None and self.salary_max is None:
            self.salary_currency = self.salary_period = None
        self.canonical_url = canonical_url(self.application_url)
        self.normalized_company_key = normalize_key(self.company_name, company=True)
        self.normalized_title_key = normalize_key(self.title)
        self.normalized_location_key = normalize_key(self.location)
        data = asdict(self)
        for key in ("content_hash", "last_updated_at"):
            data.pop(key, None)
        self.content_hash = content_hash(data)
        return self


def enrich_from_description(job: NormalizedJob) -> NormalizedJob:
    """Conservative, deterministic enrichment from title/description text."""
    text = job.description_text or ""
    if not job.required_skills and not job.preferred_skills:
        job.required_skills = extract_skills(f"{job.title}\n{text}")
    if job.experience_min_years is None and job.experience_max_years is None:
        job.experience_min_years, job.experience_max_years = extract_experience_years(text)
    if job.seniority_level is None:
        job.seniority_level = infer_seniority(job.title)
    if job.education_requirements is None:
        job.education_requirements = extract_education(text)
    return job


def html_fields(raw_html: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    return sanitize_html(raw_html)


class JobSourceConnector(ABC):
    provider: str = ""
    source_type: str = ""
    #: Days a job may go unseen before expiry, unless the source overrides it.
    default_stale_days: int = 30

    @abstractmethod
    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Return a cleaned config or raise :class:`ConnectorConfigError`."""

    @abstractmethod
    def endpoint(self, config: dict[str, Any]) -> str:
        """Documented public endpoint for this source (for admins / base_url)."""

    @abstractmethod
    def fetch_jobs(
        self, config: dict[str, Any], *, client: Optional[httpx.Client] = None
    ) -> list[dict[str, Any]]:
        """Return all raw postings (complete listing) or raise ConnectorFetchError."""

    @abstractmethod
    def normalize_job(self, raw: dict[str, Any], config: dict[str, Any]) -> NormalizedJob:
        """Map one raw posting; raise :class:`InvalidJobRecord` to skip it."""

    #: True when ``fetch_jobs`` returns the complete active listing, so jobs
    #: missing from a successful fetch can be considered for staleness.
    returns_complete_listing: bool = True

    def discover_jobs(self, config: dict[str, Any], *, client: Optional[httpx.Client] = None) -> list[Any]:
        """Raw postings for a validated config (alias of ``fetch_jobs``)."""
        return self.fetch_jobs(config, client=client)

    def health_check(self, config: dict[str, Any], *, client: Optional[httpx.Client] = None) -> dict[str, Any]:
        """Probe the source once and report a classified outcome.

        Performs a real fetch, so callers rate-limit it and never use it
        against a source that is cooling down.
        """
        from app.services.jobs.failure_classifier import FailureClass, classify_exception

        try:
            cleaned = self.validate_config(config)
            records = self.fetch_jobs(cleaned, client=client)
        except Exception as exc:  # classified, never raised to the caller
            return {"ok": False, "failure_class": classify_exception(exc).value, "detail": str(exc)[:500]}
        return {"ok": True, "failure_class": FailureClass.SUCCESS.value, "jobs_found": len(records)}

    def fetch_result(
        self, config: dict[str, Any], *, client: Optional[httpx.Client] = None,
        on_progress: Optional[Callable[[int, Optional[str]], None]] = None,
        on_batch: Optional[Callable[[list[Any]], None]] = None,
    ) -> "FetchResult":
        """Fetch plus metadata. Connectors with partial results override this.

        ``on_progress``, when given, is called with the running count of raw
        records fetched so far plus an optional short status string -
        connectors that page through results, or that fetch per-job detail
        afterwards (e.g. the RezJd aggregator), call it along the way so the
        admin UI can show live-updating progress during a long-running scrape
        instead of looking stuck. The count should never exceed the final
        number of records returned; the status string (e.g. "fetching full
        descriptions: 42/719") carries progress that doesn't change the
        count, such as a slow per-job enrichment pass after discovery is
        already complete. Connectors that fetch everything in one request
        (most of them) simply ignore it.

        ``on_batch``, when given, is called with each raw, caller-sized
        chunk of records as soon as it's ready (e.g. one page at a time),
        *before* fetching continues - so the caller can persist it right
        away rather than only after everything has been fetched. A run that
        fails partway through then has already saved everything up to that
        point. Connectors that fetch everything in one request simply ignore
        it; there every record is one chunk by definition.
        """
        return FetchResult(self.fetch_jobs(config, client=client), self.returns_complete_listing, [], {})


@dataclass
class FetchResult:
    records: list
    complete: bool
    notes: list[str]
    #: Non-secret facts to persist on the source configuration (e.g. detected ATS).
    config_updates: dict
    #: The feed answered 304 Not Modified: nothing to upsert, and every known
    #: job is still listed (so it must not drift towards expiry).
    not_modified: bool = False
