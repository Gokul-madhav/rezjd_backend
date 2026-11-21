"""First-class connectors for two more public ATS job-board APIs.

Both endpoints are the providers' own public, unauthenticated posting feeds -
the same ones their hosted career pages call:

* Ashby:           GET https://api.ashbyhq.com/posting-api/job-board/{board}
* SmartRecruiters: GET https://api.smartrecruiters.com/v1/companies/{id}/postings

The fetch/normalise logic already existed for career-site ATS detection
(``career_site_connector``); these classes expose it as directly configurable
sources so a known board does not need a crawl to be discovered first.

Configuration:
    board / company_id  required  the identifier in the board URL
    company_name        required  display name
    company_website     optional
    stale_days          optional
"""
from __future__ import annotations

import re
from typing import Any, Optional

import httpx

from app import config as app_config
from app.services.jobs.base_connector import (
    ConnectorConfigError,
    ConnectorFetchError,
    InvalidJobRecord,
    JobSourceConnector,
    NormalizedJob,
)
from app.services.jobs.career_site_connector import _fetch_ashby, _fetch_smartrecruiters
from app.services.jobs.http_client import ConnectorHTTPError
from app.services.jobs.normalization import clean_text, safe_url

_IDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class _PublicBoardConnector(JobSourceConnector):
    source_type = "ats_public_board"
    id_field = "board"
    label = "ATS"

    @property
    def default_stale_days(self) -> int:  # type: ignore[override]
        return app_config.JOB_STALE_DAYS_GREENHOUSE

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict):
            raise ConnectorConfigError("Configuration must be an object.")
        ident = str(config.get(self.id_field) or "").strip()
        if not _IDENT.match(ident):
            raise ConnectorConfigError(f"{self.id_field} is required (letters, digits, '.', '-' or '_').")
        name = clean_text(config.get("company_name"), 200)
        if not name:
            raise ConnectorConfigError("company_name is required.")
        cleaned: dict[str, Any] = {self.id_field: ident, "company_name": name}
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

    def _fetch(self, config: dict[str, Any], client: Optional[httpx.Client]) -> list[NormalizedJob]:
        raise NotImplementedError

    def fetch_jobs(self, config: dict[str, Any], *, client: Optional[httpx.Client] = None) -> list[Any]:
        try:
            return self._fetch(config, client)
        except ConnectorHTTPError as exc:
            if exc.status_code == 404:
                raise ConnectorFetchError(
                    f"{self.label} board not found (check {self.id_field})."
                ) from exc
            raise ConnectorFetchError(f"{self.label} request failed: {exc}") from exc

    def normalize_job(self, raw: Any, config: dict[str, Any]) -> NormalizedJob:
        # ``_fetch`` already returns normalised, finalised records.
        if not isinstance(raw, NormalizedJob):
            raise InvalidJobRecord(f"Unexpected {self.label} record.")
        return raw


class AshbyConnector(_PublicBoardConnector):
    provider = "ashby"
    id_field = "board"
    label = "Ashby"

    def endpoint(self, config: dict[str, Any]) -> str:
        return f"https://api.ashbyhq.com/posting-api/job-board/{config['board']}"

    def _fetch(self, config: dict[str, Any], client: Optional[httpx.Client]) -> list[NormalizedJob]:
        return _fetch_ashby(config["board"], config["company_name"], config.get("company_website"), client)


class SmartRecruitersConnector(_PublicBoardConnector):
    provider = "smartrecruiters"
    id_field = "company_id"
    label = "SmartRecruiters"

    def endpoint(self, config: dict[str, Any]) -> str:
        return f"https://api.smartrecruiters.com/v1/companies/{config['company_id']}/postings"

    def _fetch(self, config: dict[str, Any], client: Optional[httpx.Client]) -> list[NormalizedJob]:
        return _fetch_smartrecruiters(
            config["company_id"], config["company_name"], config.get("company_website"), client
        )
