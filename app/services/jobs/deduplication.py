"""Deterministic duplicate resolution for ingested jobs.

Priority:
1. Same source + same external id                      -> same job (update)
2. Same canonical application URL (any source)          -> duplicate
3. Same normalized company + title + location (active)  -> duplicate

No fuzzy/LLM matching: two different roles at the same company with the
same title but different locations stay separate.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Iterable, Optional

from sqlalchemy import select, tuple_
from sqlalchemy.orm import Session, defer

from app.db.job_models import Job
from app.services.jobs.base_connector import NormalizedJob


@dataclass
class DedupeResult:
    job: Optional[Job]
    reason: str  # "external_id" | "canonical_url" | "company_title_location" | "new"


class DuplicateResolver:
    """Resolve a batch of normalized jobs against the database in few queries."""

    def __init__(self, db: Session, source_id: uuid.UUID, batch: Iterable[NormalizedJob]):
        items = list(batch)
        self.source_id = source_id
        ext_ids = [i.external_id for i in items if i.external_id]
        urls = [i.canonical_url for i in items if i.canonical_url]
        keys = {
            (i.normalized_company_key, i.normalized_title_key, i.normalized_location_key)
            for i in items
        }

        # Large text columns are deferred: they load lazily only for rows that change.
        light = select(Job).options(defer(Job.description), defer(Job.description_text))

        self.by_external: dict[str, Job] = {}
        if ext_ids:
            for job in db.scalars(
                light.where(Job.source_id == source_id, Job.external_id.in_(ext_ids))
            ):
                self.by_external[job.external_id] = job

        self.by_url: dict[str, Job] = {}
        if urls:
            for job in db.scalars(light.where(Job.canonical_url.in_(urls))):
                self.by_url.setdefault(job.canonical_url, job)

        self.by_key: dict[tuple[str, str, str], Job] = {}
        if keys:
            stmt = light.where(
                Job.status == "active",
                tuple_(
                    Job.normalized_company_key,
                    Job.normalized_title_key,
                    Job.normalized_location_key,
                ).in_(list(keys)),
            )
            for job in db.scalars(stmt):
                self.by_key.setdefault(
                    (job.normalized_company_key, job.normalized_title_key, job.normalized_location_key),
                    job,
                )

    def resolve(self, item: NormalizedJob) -> DedupeResult:
        if item.external_id and item.external_id in self.by_external:
            return DedupeResult(self.by_external[item.external_id], "external_id")
        if item.canonical_url and item.canonical_url in self.by_url:
            return DedupeResult(self.by_url[item.canonical_url], "canonical_url")
        key = (item.normalized_company_key, item.normalized_title_key, item.normalized_location_key)
        job = self.by_key.get(key)
        # A same-source match on the key with a *different* external id is a
        # distinct requisition (e.g. two openings), not a duplicate.
        if job is not None and not (
            job.source_id == self.source_id and job.external_id and item.external_id
            and job.external_id != item.external_id
        ):
            return DedupeResult(job, "company_title_location")
        return DedupeResult(None, "new")

    def remember(self, job: Job) -> None:
        if job.external_id and job.source_id == self.source_id:
            self.by_external[job.external_id] = job
        if job.canonical_url:
            self.by_url.setdefault(job.canonical_url, job)
        self.by_key.setdefault(
            (job.normalized_company_key, job.normalized_title_key, job.normalized_location_key), job
        )
