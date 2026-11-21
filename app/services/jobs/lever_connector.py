"""Lever public Postings API connector.

Endpoint (public, no auth, documented at
https://github.com/lever/postings-api):

    GET https://api.lever.co/v0/postings/{site}?mode=json&skip=N&limit=M

Paginated with ``skip``/``limit``; we page until a short page is returned.
EU-hosted boards use ``https://api.eu.lever.co`` (set ``region: "eu"``).

Configuration (``job_sources.configuration``):
    site          required  Lever site name, e.g. "palantir"
    company_name  optional  display name (Lever postings do not include it)
    company_website optional
    region        optional  "global" (default) or "eu"
    stale_days    optional
"""
from __future__ import annotations

import re
from typing import Any, Optional

import httpx

from app import config as app_config
from app.services.jobs.base_connector import (
    ConnectorConfigError,
    ConnectorFetchError,
    FetchResult,
    InvalidJobRecord,
    JobSourceConnector,
    NormalizedJob,
    enrich_from_description,
    html_fields,
)
from app.services.jobs.http_client import NOT_MODIFIED, ConnectorHTTPError, NotModified, get_json
from app.services.jobs.normalization import (
    clean_text,
    country_from_code,
    normalize_currency,
    normalize_employment_type,
    normalize_salary_period,
    normalize_workplace_type,
    parse_datetime,
    parse_location,
    safe_url,
    to_decimal,
)

_SITE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,99}$")
_HOSTS = {"global": "https://api.lever.co", "eu": "https://api.eu.lever.co"}
PAGE_SIZE = 100


class LeverConnector(JobSourceConnector):
    provider = "lever"
    source_type = "ats_public_board"

    @property
    def default_stale_days(self) -> int:  # type: ignore[override]
        return app_config.JOB_STALE_DAYS_LEVER

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict):
            raise ConnectorConfigError("Configuration must be an object.")
        site = str(config.get("site") or "").strip().lower()
        if not _SITE.match(site):
            raise ConnectorConfigError("site is required (letters, digits, '-', '_' or '.').")
        region = str(config.get("region") or "global").strip().lower()
        if region not in _HOSTS:
            raise ConnectorConfigError("region must be 'global' or 'eu'.")
        cleaned: dict[str, Any] = {"site": site, "region": region}
        if config.get("company_name"):
            name = clean_text(config["company_name"], 200)
            if name:
                cleaned["company_name"] = name
        if config.get("company_website"):
            site_url = safe_url(config["company_website"])
            if not site_url:
                raise ConnectorConfigError("company_website must be an http(s) URL.")
            cleaned["company_website"] = site_url
        if config.get("stale_days") is not None:
            try:
                days = int(config["stale_days"])
            except (TypeError, ValueError) as exc:
                raise ConnectorConfigError("stale_days must be an integer.") from exc
            if not 1 <= days <= 365:
                raise ConnectorConfigError("stale_days must be between 1 and 365.")
            cleaned["stale_days"] = days
        return cleaned

    def endpoint(self, config: dict[str, Any]) -> str:
        return f"{_HOSTS[config.get('region', 'global')]}/v0/postings/{config['site']}"

    def fetch_result(self, config: dict[str, Any], *, client: Optional[httpx.Client] = None,
                     on_progress=None, on_batch=None) -> FetchResult:
        """Conditional fetch: an unchanged first page costs one 304 response."""
        validators = dict(config.get("_http_validators") or {})
        try:
            jobs = self.fetch_jobs({**config, "_http_validators": validators}, client=client)
        except NotModified:
            return FetchResult([], False, ["Postings unchanged since the last run (HTTP 304)."], {},
                               not_modified=True)
        # Validators describe page 1 only, so they are kept only when the
        # whole listing fitted on that page.
        updates = {"_http_validators": validators if len(jobs) < PAGE_SIZE else {}}
        return FetchResult(jobs, True, [], updates)

    def fetch_jobs(
        self, config: dict[str, Any], *, client: Optional[httpx.Client] = None
    ) -> list[dict[str, Any]]:
        validators = config.get("_http_validators")
        validators = validators if isinstance(validators, dict) else None
        results: list[dict[str, Any]] = []
        skip = 0
        cap = app_config.JOB_INGESTION_MAX_JOBS_PER_SOURCE
        while len(results) < cap:
            try:
                page = get_json(
                    self.endpoint(config),
                    params={"mode": "json", "skip": skip, "limit": PAGE_SIZE},
                    client=client,
                    validators=validators if skip == 0 else None,
                )
            except ConnectorHTTPError as exc:
                if exc.status_code == 404:
                    raise ConnectorFetchError("Lever site not found (check site).") from exc
                raise ConnectorFetchError(f"Lever request failed: {exc}") from exc
            if page is NOT_MODIFIED:
                raise NotModified()
            if not isinstance(page, list):
                raise ConnectorFetchError("Unexpected Lever response format.")
            results.extend(p for p in page if isinstance(p, dict))
            if len(page) < PAGE_SIZE:
                break
            skip += PAGE_SIZE
        return results[:cap]

    def normalize_job(self, raw: dict[str, Any], config: dict[str, Any]) -> NormalizedJob:
        external_id = raw.get("id")
        if not isinstance(external_id, str) or not external_id.strip():
            raise InvalidJobRecord("Lever posting without id.")
        title = clean_text(raw.get("text"), 300)
        url = safe_url(raw.get("hostedUrl")) or safe_url(raw.get("applyUrl"))
        if not title or not url:
            raise InvalidJobRecord("Lever posting without title or valid URL.")

        categories = raw.get("categories") if isinstance(raw.get("categories"), dict) else {}
        location = clean_text(categories.get("location"), 300)
        all_locations = [
            clean_text(l, 120) for l in categories.get("allLocations") or [] if isinstance(l, str)
        ]
        if not location and all_locations:
            location = ", ".join(l for l in all_locations if l)[:300] or None
        city, country = parse_location(location)
        country = country_from_code(raw.get("country")) or country

        html_parts = [raw.get("description") or ""]
        for block in raw.get("lists") or []:
            if isinstance(block, dict) and block.get("text"):
                html_parts.append(f"<h3>{block.get('text')}</h3>{block.get('content') or ''}")
        if raw.get("additional"):
            html_parts.append(raw["additional"])
        description, description_text = html_fields("".join(html_parts))

        salary = raw.get("salaryRange") if isinstance(raw.get("salaryRange"), dict) else {}
        salary_min = to_decimal(salary.get("min"))
        salary_max = to_decimal(salary.get("max"))
        commitment = clean_text(categories.get("commitment"), 200)

        job = NormalizedJob(
            external_id=external_id.strip(),
            title=title,
            company_name=config.get("company_name") or config["site"],
            company_website=config.get("company_website"),
            application_url=url,
            description=description,
            description_text=description_text,
            employment_type=normalize_employment_type(commitment),
            employment_type_raw=commitment,
            workplace_type=normalize_workplace_type(raw.get("workplaceType"), location),
            location=location,
            city=city,
            country=country,
            salary_min=salary_min,
            salary_max=salary_max,
            salary_currency=normalize_currency(salary.get("currency")),
            salary_period=normalize_salary_period(salary.get("interval")),
            department=clean_text(categories.get("department") or categories.get("team"), 200),
            posted_at=parse_datetime(raw.get("createdAt")),
        )
        return enrich_from_description(job).finalize()
