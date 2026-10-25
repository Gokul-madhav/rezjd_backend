"""Shared helpers for Phase 2 job tests (no network access)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import httpx

FIXTURES = Path(__file__).parent / "fixtures" / "jobs"


def load_fixture(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), timeout=5)


def gh_job(job_id: int, title: str = "Backend Engineer", location: str = "Remote, India",
           content: Optional[str] = None, **extra) -> dict:
    job = {
        "id": job_id,
        "title": title,
        "absolute_url": f"https://boards.greenhouse.io/acme/jobs/{job_id}",
        "location": {"name": location},
        "content": content if content is not None else (
            "&lt;p&gt;We need 3+ years of experience with Python, FastAPI and PostgreSQL. "
            "Docker and Kubernetes are a plus.&lt;/p&gt;" + "&lt;p&gt;Build APIs.&lt;/p&gt;" * 30
        ),
        "updated_at": "2026-10-01T10:00:00-04:00",
        "first_published": "2026-09-30T10:00:00-04:00",
        "company_name": "Acme",
        "departments": [{"name": "Engineering"}],
        "metadata": [],
    }
    job.update(extra)
    return job


def gh_handler(jobs_by_call: list[list[dict]]):
    """Return a MockTransport handler serving successive board responses."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx = min(calls["n"], len(jobs_by_call) - 1)
        calls["n"] += 1
        return httpx.Response(200, json={"jobs": jobs_by_call[idx], "meta": {"total": len(jobs_by_call[idx])}})

    return handler, calls
