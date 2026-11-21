"""SQLAlchemy models for the Phase 2 Job Intelligence Engine."""
from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import (
    Base,
    CreatedAtMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    json_type,
    utcnow,
)

JOB_STATUSES = ("active", "expired", "closed", "removed")
WORKPLACE_TYPES = ("remote", "hybrid", "onsite", "unknown")
EMPLOYMENT_TYPES = (
    "full_time", "part_time", "contract", "internship", "temporary", "freelance", "other",
)
SALARY_PERIODS = ("year", "month", "week", "day", "hour")
RUN_STATUSES = ("running", "succeeded", "partial", "failed")


class JobSource(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A configured, permitted job source (one connector + board/company)."""

    __tablename__ = "job_sources"

    name: Mapped[str] = mapped_column(String(200), nullable=False)
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    base_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    # Non-secret connector settings only (board token, company name, stale_days).
    configuration: Mapped[dict] = mapped_column(json_type(), nullable=False, default=dict)
    is_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default="true"
    )
    last_attempted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_successful_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error_summary: Mapped[Optional[str]] = mapped_column(String(2000), nullable=True)
    # Per-source schedule override. Null means "use the global scheduler
    # default interval" (see SchedulerSetting). Both columns already exist in
    # the database from a previously-reverted feature (migration
    # 0005_source_registry) - reused here rather than re-adding them.
    crawl_interval_minutes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    next_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # Source health / circuit breaker. ``source_status``, ``consecutive_failures``
    # and ``last_failure_at`` also pre-exist in the database (migration
    # 0005_source_registry) and are reused instead of adding duplicates.
    #   active                  healthy, collected on schedule
    #   temporarily_unavailable cooling down after a transient/rate-limit failure
    #   blocked                 access denied / bot challenge: needs manual intervention
    source_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="active", server_default="active"
    )
    consecutive_failures: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    last_failure_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_failure_class: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    # No scheduled or manual fetch is attempted before this time.
    cooldown_until: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("provider", "name", name="uq_job_sources_provider_name"),
    )


class Job(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "jobs"

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("job_sources.id", ondelete="CASCADE"), nullable=False, index=True
    )
    external_id: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    company_name: Mapped[str] = mapped_column(String(200), nullable=False)
    company_website: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    company_logo_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    application_url: Mapped[str] = mapped_column(String(1000), nullable=False)
    canonical_url: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True, index=True)
    # Full HTML is kept out of Postgres when R2 is configured (see
    # app.services.storage); description_html_r2_key points to the object
    # there. description is the inline fallback used when R2 is disabled or
    # a given upload failed. description_text (used for matching/search)
    # always lives here regardless.
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    description_html_r2_key: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    description_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    employment_type: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    employment_type_raw: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    workplace_type: Mapped[str] = mapped_column(
        String(20), nullable=False, default="unknown", server_default="unknown"
    )
    location: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    city: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    country: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    salary_min: Mapped[Optional[Decimal]] = mapped_column(Numeric(14, 2), nullable=True)
    salary_max: Mapped[Optional[Decimal]] = mapped_column(Numeric(14, 2), nullable=True)
    salary_currency: Mapped[Optional[str]] = mapped_column(String(3), nullable=True)
    salary_period: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    experience_min_years: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    experience_max_years: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    seniority_level: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    department: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    required_skills: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    preferred_skills: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    education_requirements: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    posted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    application_deadline: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    last_updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    normalized_company_key: Mapped[str] = mapped_column(String(200), nullable=False)
    normalized_title_key: Mapped[str] = mapped_column(String(300), nullable=False)
    normalized_location_key: Mapped[str] = mapped_column(
        String(300), nullable=False, default="", server_default=""
    )
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="active", server_default="active"
    )
    status_changed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Admin-only visibility override: hidden jobs are excluded from every
    # user-facing listing/search/match but stay in the database (distinct
    # from `status`, which reflects the source's own posting lifecycle).
    # Not touched by re-ingestion, so a hide decision survives future scrapes.
    is_hidden: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")

    source: Mapped["JobSource"] = relationship()
    skills: Mapped[list["JobSkill"]] = relationship(
        back_populates="job", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        UniqueConstraint("source_id", "external_id", name="uq_jobs_source_external"),
        Index("ix_jobs_status_posted", "status", "posted_at"),
        Index("ix_jobs_status_first_seen", "status", "first_seen_at"),
        Index(
            "ix_jobs_dedupe_key",
            "normalized_company_key", "normalized_title_key", "normalized_location_key",
        ),
        Index("ix_jobs_workplace", "workplace_type"),
        Index("ix_jobs_country", "country"),
        CheckConstraint(
            "status IN ('active', 'expired', 'closed', 'removed')", name="job_status_allowed"
        ),
        CheckConstraint(
            "workplace_type IN ('remote', 'hybrid', 'onsite', 'unknown')",
            name="job_workplace_allowed",
        ),
        CheckConstraint(
            "salary_min IS NULL OR salary_max IS NULL OR salary_max >= salary_min",
            name="job_salary_order",
        ),
    )


class JobSkill(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Job ↔ skill link, reusing the shared Phase 1 skills catalog."""

    __tablename__ = "job_skills"

    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    skill_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("skills.id", ondelete="CASCADE"), nullable=False, index=True
    )
    skill_type: Mapped[str] = mapped_column(
        String(20), nullable=False, default="extracted", server_default="extracted"
    )

    job: Mapped["Job"] = relationship(back_populates="skills")

    __table_args__ = (
        UniqueConstraint("job_id", "skill_id", name="uq_job_skills_job_skill"),
        CheckConstraint(
            "skill_type IN ('required', 'preferred', 'extracted')", name="job_skill_type_allowed"
        ),
    )


class SavedJob(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "saved_jobs"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    notes: Mapped[Optional[str]] = mapped_column(String(2000), nullable=True)
    saved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    job: Mapped["Job"] = relationship()

    __table_args__ = (
        UniqueConstraint("user_id", "job_id", name="uq_saved_jobs_user_job"),
        Index("ix_saved_jobs_user_saved", "user_id", "saved_at"),
    )


class JobPreference(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "job_preferences"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )
    target_roles: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    preferred_locations: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    preferred_countries: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    preferred_workplace_types: Mapped[list] = mapped_column(
        json_type(), nullable=False, default=list
    )
    preferred_employment_types: Mapped[list] = mapped_column(
        json_type(), nullable=False, default=list
    )
    experience_level: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    minimum_salary: Mapped[Optional[Decimal]] = mapped_column(Numeric(14, 2), nullable=True)
    salary_currency: Mapped[Optional[str]] = mapped_column(String(3), nullable=True)
    salary_period: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    excluded_companies: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    required_skills: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    alerts_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    alert_min_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)


class JobMatch(UUIDPrimaryKeyMixin, Base):
    """Persisted, reproducible match score for one user/job/algorithm version."""

    __tablename__ = "job_matches"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # Hash of the profile/preference inputs and job content used for scoring.
    profile_version: Mapped[str] = mapped_column(String(64), nullable=False)
    match_score: Mapped[int] = mapped_column(Integer, nullable=False)
    skill_match_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    role_match_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    experience_match_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    location_match_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    description_match_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    salary_match_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    matched_skills: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    missing_skills: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    explanation: Mapped[dict] = mapped_column(json_type(), nullable=False, default=dict)
    algorithm_version: Mapped[str] = mapped_column(String(20), nullable=False)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    __table_args__ = (
        UniqueConstraint(
            "user_id", "job_id", "algorithm_version", name="uq_job_matches_user_job_algo"
        ),
        Index("ix_job_matches_user_score", "user_id", "match_score"),
        CheckConstraint("match_score >= 0 AND match_score <= 100", name="job_match_range"),
    )


class JobIngestionRun(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "job_ingestion_runs"

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("job_sources.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running")
    trigger: Mapped[str] = mapped_column(
        String(20), nullable=False, default="cli", server_default="cli"
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    records_fetched: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_created: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_updated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_unchanged: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_skipped: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_expired: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_summary: Mapped[Optional[str]] = mapped_column(String(4000), nullable=True)
    # Human-readable collection notes (strategy used, ATS detected, crawl limits).
    notes: Mapped[Optional[str]] = mapped_column(String(4000), nullable=True)
    # FailureClass of the fetch (SUCCESS, RATE_LIMITED, CHALLENGE_REQUIRED, ...).
    failure_class: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)

    __table_args__ = (
        Index("ix_job_ingestion_runs_source_started", "source_id", "started_at"),
        CheckConstraint(
            "status IN ('running', 'succeeded', 'partial', 'failed')", name="run_status_allowed"
        ),
    )


class Notification(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Minimal in-app notification (no email/SMS/push in Phase 2)."""

    __tablename__ = "notifications"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    type: Mapped[str] = mapped_column(String(50), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    message: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)
    related_job_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("jobs.id", ondelete="SET NULL"), nullable=True
    )
    read_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        UniqueConstraint("user_id", "type", "related_job_id", name="uq_notifications_dedupe"),
        Index("ix_notifications_user_created", "user_id", "created_at"),
    )


SCHEDULER_SETTING_ID = "job_sources"


class SchedulerSetting(TimestampMixin, Base):
    """Singleton row (id=SCHEDULER_SETTING_ID) controlling the in-process job scheduler."""

    __tablename__ = "scheduler_settings"

    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    interval_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=360, server_default="360")
    last_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_run_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    last_run_summary: Mapped[Optional[str]] = mapped_column(String(2000), nullable=True)
    # Old-job cleanup, controlled from the admin panel. Off until an admin
    # turns it on; when on, jobs posted more than cleanup_max_age_days ago
    # (unless a user saved them) are deleted by the periodic sweep.
    cleanup_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    cleanup_max_age_days: Mapped[int] = mapped_column(Integer, nullable=False, default=7, server_default="7")
    cleanup_last_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    cleanup_last_summary: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    # Single-collector lease: only the server process holding a fresh lease
    # runs scheduled scrapes, so two deployments sharing this database (e.g.
    # a laptop and production) can never collect at the same time.
    lease_owner: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    lease_until: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint("interval_minutes >= 5 AND interval_minutes <= 10080", name="scheduler_interval_range"),
        CheckConstraint("cleanup_max_age_days >= 1 AND cleanup_max_age_days <= 3650", name="scheduler_cleanup_days_range"),
    )
