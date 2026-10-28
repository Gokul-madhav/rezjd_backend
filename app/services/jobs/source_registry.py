"""Registry of implemented connectors.

Only providers listed here can be configured. LinkedIn, Indeed, Naukri and
other job boards whose terms prohibit automated collection are intentionally
absent (and their domains are rejected by ``safe_fetch``); add an
authorized/licensed API connector here when one is available.
"""
from __future__ import annotations

from app.services.jobs.base_connector import ConnectorConfigError, JobSourceConnector
from app.services.jobs.career_site_connector import CareerSiteConnector
from app.services.jobs.greenhouse_connector import GreenhouseConnector
from app.services.jobs.hiringcafe_connector import HiringCafeConnector
from app.services.jobs.lever_connector import LeverConnector

_CONNECTORS: dict[str, JobSourceConnector] = {
    "greenhouse": GreenhouseConnector(),
    "lever": LeverConnector(),
    "career_site": CareerSiteConnector(),
    # Deliberate, accepted exception to the policy above - see
    # hiringcafe_connector.py's module docstring.
    "hiringcafe": HiringCafeConnector(),
}


def supported_providers() -> list[str]:
    return sorted(_CONNECTORS)


def get_connector(provider: str) -> JobSourceConnector:
    connector = _CONNECTORS.get((provider or "").strip().lower())
    if connector is None:
        raise ConnectorConfigError(
            f"Unsupported provider. Supported: {', '.join(supported_providers())}."
        )
    return connector
