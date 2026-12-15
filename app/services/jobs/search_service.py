"""Job search: validated filters, explicit sort options, bounded pagination.

Keyword search uses PostgreSQL full-text search (GIN index from migration
0003) and falls back to case-insensitive LIKE on other dialects (tests).
No client-supplied SQL fragments are ever interpolated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional

from sqlalchemy import Select, exists, func, literal, literal_column, or_, select
from sqlalchemy.orm import Session, defer, joinedload

from app.db.job_models import Job, JobMatch, JobSkill, SavedJob
from app.db.models import Skill
from app.services.jobs.matching_service import ALGORITHM_VERSION
from app.services.jobs.skills_vocab import skill_key

SORT_OPTIONS = ("relevance", "recent", "match", "salary")


@dataclass
class JobFilters:
    q: Optional[str] = None
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    country: Optional[str] = None
    workplace_types: list[str] = field(default_factory=list)
    employment_types: list[str] = field(default_factory=list)
    seniority: list[str] = field(default_factory=list)
    salary_min: Optional[Decimal] = None
    salary_max: Optional[Decimal] = None
    skills: list[str] = field(default_factory=list)
    posted_after: Optional[datetime] = None
    posted_before: Optional[datetime] = None
    min_match: Optional[int] = None
    saved: Optional[bool] = None
    include_inactive: bool = False


def _fts_vector():
    return func.to_tsvector(
        "english",
        func.coalesce(Job.title, "") + literal(" ") + func.coalesce(Job.company_name, "")
        + literal(" ") + func.coalesce(Job.location, "") + literal(" ")
        + func.coalesce(Job.description_text, ""),
    )


def _like(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def build_query(db: Session, filters: JobFilters, user_id) -> tuple[Select, Optional[object]]:
    """Return (statement, relevance_expression_or_None)."""
    dialect = db.get_bind().dialect.name
    # Full HTML is only needed on the detail page.
    stmt = select(Job).options(defer(Job.description), joinedload(Job.source))
    relevance = None
    stmt = stmt.where(Job.is_hidden.is_(False))
    if not filters.include_inactive:
        stmt = stmt.where(Job.status == "active")

    if filters.q:
        if dialect == "postgresql":
            tsq = func.websearch_to_tsquery("english", filters.q)
            # WHERE uses the indexed expression; ranking weights title > company > rest.
            stmt = stmt.where(_fts_vector().op("@@")(tsq))
            def weight(label: str):
                # setweight() takes the internal "char" type; a bound VARCHAR fails.
                return literal_column(f"'{label}'::\"char\"")

            weighted = (
                func.setweight(func.to_tsvector("english", func.coalesce(Job.title, "")), weight("A"))
                .op("||")(func.setweight(func.to_tsvector("english", func.coalesce(Job.company_name, "")), weight("B")))
                .op("||")(func.setweight(_fts_vector(), weight("D")))
            )
            relevance = func.ts_rank_cd(weighted, tsq)
        else:
            pattern = _like(filters.q)
            stmt = stmt.where(or_(
                Job.title.ilike(pattern, escape="\\"),
                Job.company_name.ilike(pattern, escape="\\"),
                Job.description_text.ilike(pattern, escape="\\"),
                Job.location.ilike(pattern, escape="\\"),
            ))
    if filters.title:
        stmt = stmt.where(Job.title.ilike(_like(filters.title), escape="\\"))
    if filters.company:
        stmt = stmt.where(Job.company_name.ilike(_like(filters.company), escape="\\"))
    if filters.location:
        stmt = stmt.where(Job.location.ilike(_like(filters.location), escape="\\"))
    if filters.country:
        stmt = stmt.where(func.lower(Job.country) == filters.country.strip().lower())
    if filters.workplace_types:
        stmt = stmt.where(Job.workplace_type.in_(filters.workplace_types))
    if filters.employment_types:
        stmt = stmt.where(Job.employment_type.in_(filters.employment_types))
    if filters.seniority:
        stmt = stmt.where(Job.seniority_level.in_(filters.seniority))
    if filters.salary_min is not None:
        stmt = stmt.where(func.coalesce(Job.salary_max, Job.salary_min) >= filters.salary_min)
    if filters.salary_max is not None:
        stmt = stmt.where(func.coalesce(Job.salary_min, Job.salary_max) <= filters.salary_max)
    if filters.posted_after:
        stmt = stmt.where(func.coalesce(Job.posted_at, Job.first_seen_at) >= filters.posted_after)
    if filters.posted_before:
        stmt = stmt.where(func.coalesce(Job.posted_at, Job.first_seen_at) <= filters.posted_before)
    for name in filters.skills[:10]:
        key = skill_key(name)
        stmt = stmt.where(exists(
            select(JobSkill.id).join(Skill, Skill.id == JobSkill.skill_id)
            .where(JobSkill.job_id == Job.id, Skill.normalized_name == key)
        ))
    if filters.saved is not None and user_id is not None:
        saved_q = exists(select(SavedJob.id).where(SavedJob.job_id == Job.id, SavedJob.user_id == user_id))
        stmt = stmt.where(saved_q if filters.saved else ~saved_q)
    if filters.min_match is not None and user_id is not None:
        stmt = stmt.where(exists(
            select(JobMatch.id).where(
                JobMatch.job_id == Job.id, JobMatch.user_id == user_id,
                JobMatch.algorithm_version == ALGORITHM_VERSION,
                JobMatch.match_score >= filters.min_match,
            )
        ))
    return stmt, relevance


def search_jobs(
    db: Session, filters: JobFilters, *, user_id=None, sort: str = "relevance",
    limit: int = 20, offset: int = 0,
) -> tuple[list[Job], int]:
    if sort not in SORT_OPTIONS:
        raise ValueError("Unsupported sort option.")
    stmt, relevance = build_query(db, filters, user_id)
    count = select(func.count()).select_from(stmt.order_by(None).subquery())

    recency = func.coalesce(Job.posted_at, Job.first_seen_at)
    if sort == "match" and user_id is not None:
        score = (
            select(JobMatch.match_score).where(
                JobMatch.job_id == Job.id, JobMatch.user_id == user_id,
                JobMatch.algorithm_version == ALGORITHM_VERSION,
            ).correlate(Job).scalar_subquery()
        )
        stmt = stmt.order_by(func.coalesce(score, -1).desc(), recency.desc(), Job.id)
    elif sort == "salary":
        stmt = stmt.order_by(
            func.coalesce(Job.salary_max, Job.salary_min).desc().nulls_last(), recency.desc(), Job.id
        )
    elif sort == "relevance" and relevance is not None:
        stmt = stmt.order_by(relevance.desc(), recency.desc(), Job.id)
    else:
        stmt = stmt.order_by(recency.desc().nulls_last(), Job.id)
    # The total comes back with the page, in one round trip.
    rows = db.execute(stmt.add_columns(count.scalar_subquery()).limit(limit).offset(offset)).all()
    if rows:
        return [row[0] for row in rows], int(rows[0][1])
    # A page past the end has no row to carry the total.
    return [], int(db.scalar(count) or 0) if offset else 0
