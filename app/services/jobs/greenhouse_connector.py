"""Greenhouse public Job Board API connector.

Endpoint (public, no auth, documented at
https://developers.greenhouse.io/job-board.html):

    GET https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true

The list endpoint returns the board's complete set of published jobs in one
response (no pagination). ``pay_transparency=true`` adds structured pay ranges
when the employer publishes them.

Configuration (``job_sources.configuration``):
    board_token   required  e.g. "gitlab"
    company_name  optional  display name override
    company_website optional
    stale_days    optional  override the expiry threshold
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
    normalize_currency,
    normalize_employment_type,
    normalize_workplace_type,
    parse_datetime,
    parse_location,
    safe_url,
    to_decimal,
)

_BOARD_TOKEN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,99}$")
API_BASE = "https://boards-api.greenhouse.io/v1/boards"


def _metadata_value(raw: dict[str, Any], *names: str) -> Optional[str]:
    for item in raw.get("metadata") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip().lower()
        if name in names:
            value = item.get("value")
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value if v)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


class GreenhouseConnector(JobSourceConnector):
    provider = "greenhouse"
    source_type = "ats_public_board"

    @property
    def default_stale_days(self) -> int:  # type: ignore[override]
        return app_config.JOB_STALE_DAYS_GREENHOUSE

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict):
            raise ConnectorConfigError("Configuration must be an object.")
        token = str(config.get("board_token") or "").strip().lower()
        if not _BOARD_TOKEN.match(token):
            raise ConnectorConfigError(
                "board_token is required (letters, digits, '-' or '_')."
            )
        cleaned: dict[str, Any] = {"board_token": token}
        if config.get("company_name"):
            name = clean_text(config["company_name"], 200)
            if name:
                cleaned["company_name"] = name
        if config.get("company_website"):
            site = safe_url(config["company_website"])
            if not site:
                raise ConnectorConfigError("company_website must be an http(s) URL.")
            cleaned["company_website"] = site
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
        return f"{API_BASE}/{config['board_token']}/jobs"

    def fetch_jobs(
        self, config: dict[str, Any], *, client: Optional[httpx.Client] = None
    ) -> list[dict[str, Any]]:
        # ``_http_validators`` (when present) is updated in place by get_json.
        validators = config.get("_http_validators")
        try:
            payload = get_json(
                self.endpoint(config),
                params={"content": "true", "pay_transparency": "true"},
                client=client,
                validators=validators if isinstance(validators, dict) else None,
            )
        except ConnectorHTTPError as exc:
            if exc.status_code == 404:
                raise ConnectorFetchError("Greenhouse board not found (check board_token).") from exc
            raise ConnectorFetchError(f"Greenhouse request failed: {exc}") from exc
        if payload is NOT_MODIFIED:
            raise NotModified()
        if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
            raise ConnectorFetchError("Unexpected Greenhouse response format.")
        jobs = [j for j in payload["jobs"] if isinstance(j, dict)]
        return jobs[: app_config.JOB_INGESTION_MAX_JOBS_PER_SOURCE]

    def fetch_result(self, config: dict[str, Any], *, client: Optional[httpx.Client] = None,
                     on_progress=None, on_batch=None) -> FetchResult:
        """Conditional fetch: an unchanged board costs one 304 response."""
        validators = dict(config.get("_http_validators") or {})
        try:
            jobs = self.fetch_jobs({**config, "_http_validators": validators}, client=client)
        except NotModified:
            return FetchResult([], False, ["Board unchanged since the last run (HTTP 304)."], {},
                               not_modified=True)
        return FetchResult(jobs, True, [], {"_http_validators": validators})

    def normalize_job(self, raw: dict[str, Any], config: dict[str, Any]) -> NormalizedJob:
        external_id = raw.get("id")
        if external_id is None or isinstance(external_id, bool):
            raise InvalidJobRecord("Greenhouse job without id.")
        title = clean_text(raw.get("title"), 300)
        url = safe_url(raw.get("absolute_url"))
        company = (
            config.get("company_name")
            or clean_text(raw.get("company_name"), 200)
            or config["board_token"]
        )
        if not title or not url:
            raise InvalidJobRecord("Greenhouse job without title or valid URL.")

        location = None
        if isinstance(raw.get("location"), dict):
            location = clean_text(raw["location"].get("name"), 300)
        city, country = parse_location(location)
        description, description_text = html_fields(raw.get("content"))

        departments = [
            clean_text(d.get("name"), 200)
            for d in raw.get("departments") or [] if isinstance(d, dict)
        ]
        employment_raw = _metadata_value(
            raw, "employment type", "employment_type", "job type", "time type", "type"
        )
        workplace_raw = _metadata_value(raw, "workplace type", "location type", "remote", "work type")

        salary_min = salary_max = None
        currency = None
        ranges = [r for r in raw.get("pay_input_ranges") or [] if isinstance(r, dict)]
        if ranges:
            first = ranges[0]
            salary_min = to_decimal((first.get("min_cents") or 0) / 100) if first.get("min_cents") is not None else None
            salary_max = to_decimal((first.get("max_cents") or 0) / 100) if first.get("max_cents") is not None else None
            currency = normalize_currency(first.get("currency_type"))

        job = NormalizedJob(
            external_id=str(external_id),
            title=title,
            company_name=company,
            company_website=config.get("company_website"),
            application_url=url,
            description=description,
            description_text=description_text,
            employment_type=normalize_employment_type(employment_raw),
            employment_type_raw=clean_text(employment_raw, 200),
            workplace_type=normalize_workplace_type(workplace_raw, location),
            location=location,
            city=city,
            country=country,
            salary_min=salary_min,
            salary_max=salary_max,
            salary_currency=currency if (salary_min or salary_max) else None,
            # Greenhouse pay ranges are annual base salary unless stated otherwise;
            # the API does not expose the interval, so leave it unknown.
            salary_period=None,
            department=next((d for d in departments if d), None),
            posted_at=parse_datetime(raw.get("first_published")),
            last_updated_at=parse_datetime(raw.get("updated_at")),
            application_deadline=parse_datetime(raw.get("application_deadline")),
        )
        return enrich_from_description(job).finalize()
