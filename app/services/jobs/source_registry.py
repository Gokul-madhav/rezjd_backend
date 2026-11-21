"""Registry of implemented connectors.

Only providers listed here can be configured. LinkedIn, Indeed, Naukri and
other job boards whose terms prohibit automated collection are intentionally
absent (and their domains are rejected by ``safe_fetch``); add an
authorized/licensed API connector here when one is available.
"""
from __future__ import annotations

from app.services.jobs.ats_connectors import AshbyConnector, SmartRecruitersConnector
from app.services.jobs.base_connector import ConnectorConfigError, JobSourceConnector
from app.services.jobs.career_site_connector import CareerSiteConnector
from app.services.jobs.greenhouse_connector import GreenhouseConnector
from app.services.jobs.hiringcafe_connector import HiringCafeConnector
from app.services.jobs.lever_connector import LeverConnector

_CONNECTORS: dict[str, JobSourceConnector] = {
    "greenhouse": GreenhouseConnector(),
    "lever": LeverConnector(),
    "ashby": AshbyConnector(),
    "smartrecruiters": SmartRecruitersConnector(),
    "career_site": CareerSiteConnector(),
    # Deliberate, accepted exception to the policy above - see
    # hiringcafe_connector.py's module docstring.
    "hiringcafe": HiringCafeConnector(),
}


def supported_providers() -> list[str]:
    return sorted(_CONNECTORS)


#: Human description of each provider and its access mechanism (shown to admins).
PROVIDER_INFO: dict[str, dict[str, str]] = {
    "greenhouse": {"label": "Greenhouse", "access": "Official public Job Board API",
                   "config": "board_token"},
    "lever": {"label": "Lever", "access": "Official public Postings API", "config": "site"},
    "ashby": {"label": "Ashby", "access": "Public posting API", "config": "board, company_name"},
    "smartrecruiters": {"label": "SmartRecruiters", "access": "Public Posting API",
                        "config": "company_id, company_name"},
    "career_site": {"label": "Company career site",
                    "access": "ATS detection, then JSON-LD / HTML of public pages (robots.txt honoured)",
                    "config": "career_url, company_name"},
    "hiringcafe": {"label": "HiringCafe aggregator",
                   "access": "Aggregator listing pages (existing RezJd scraper, unchanged)",
                   "config": "url or search_query"},
}


def get_connector(provider: str) -> JobSourceConnector:
    connector = _CONNECTORS.get((provider or "").strip().lower())
    if connector is None:
        raise ConnectorConfigError(
            f"Unsupported provider. Supported: {', '.join(supported_providers())}."
        )
    return connector
