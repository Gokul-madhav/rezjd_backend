"""Pydantic schemas for the Phase 2 Job Intelligence API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.career import _clean_list

WorkplaceType = Literal["remote", "hybrid", "onsite", "unknown"]
EmploymentType = Literal[
    "full_time", "part_time", "contract", "internship", "temporary", "freelance", "other"
]
SalaryPeriod = Literal["year", "month", "week", "day", "hour"]
ExperienceLevel = Literal[
    "intern", "junior", "mid", "senior", "lead", "principal", "director", "executive"
]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class MatchSummary(BaseModel):
    score: int
    label: str
    label_text: str
    confidence: Optional[str] = None
    reason: Optional[str] = None
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)


class JobListItem(ORM):
    id: UUID
    title: str
    company_name: str
    company_logo_url: Optional[str] = None
    application_url: str
    location: Optional[str] = None
    city: Optional[str] = None
    country: Optional[str] = None
    workplace_type: str
    employment_type: Optional[str] = None
    seniority_level: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None
    posted_at: Optional[datetime] = None
    first_seen_at: datetime
    status: str
    required_skills: list[str] = Field(default_factory=list)
    snippet: Optional[str] = None
    source_provider: Optional[str] = None
    is_saved: bool = False
    match: Optional[MatchSummary] = None


class JobDetail(JobListItem):
    description: Optional[str] = None
    company_website: Optional[str] = None
    employment_type_raw: Optional[str] = None
    department: Optional[str] = None
    preferred_skills: list[str] = Field(default_factory=list)
    experience_min_years: Optional[int] = None
    experience_max_years: Optional[int] = None
    education_requirements: Optional[str] = None
    application_deadline: Optional[datetime] = None
    last_seen_at: datetime
    saved_notes: Optional[str] = None


class Pagination(BaseModel):
    total: int
    limit: int
    offset: int
    has_more: bool


class JobListResponse(BaseModel):
    items: list[JobListItem]
    pagination: Pagination


class RecommendationResponse(BaseModel):
    items: list[JobListItem]
    pagination: Pagination
    profile_completeness: dict[str, Any]


class MatchDimensionOut(BaseModel):
    key: str
    weight: float
    score: Optional[int] = None
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)


class JobMatchOut(BaseModel):
    job_id: UUID
    score: int
    label: str
    label_text: str
    confidence: str
    matched_skills: list[str]
    missing_skills: list[str]
    matched_preferred_skills: list[str] = Field(default_factory=list)
    dimensions: list[MatchDimensionOut]
    highlights: list[str]
    limitations: list[str]
    disclaimer: str
    algorithm_version: str
    computed_at: datetime


class MatchProfileRequest(BaseModel):
    job_ids: list[UUID] = Field(..., min_length=1, max_length=50)


class SaveJobRequest(BaseModel):
    job_id: UUID
    notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("notes")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return value.strip() or None if value is not None else None


class SavedJobNotesUpdate(BaseModel):
    notes: Optional[str] = Field(default=None, max_length=2000)


class SavedJobOut(BaseModel):
    id: UUID
    saved_at: datetime
    notes: Optional[str] = None
    job: JobListItem


class SavedJobListResponse(BaseModel):
    items: list[SavedJobOut]
    pagination: Pagination


class JobPreferenceIn(BaseModel):
    target_roles: Optional[list[str]] = None
    preferred_locations: Optional[list[str]] = None
    preferred_countries: Optional[list[str]] = None
    preferred_workplace_types: Optional[list[WorkplaceType]] = None
    preferred_employment_types: Optional[list[EmploymentType]] = None
    experience_level: Optional[ExperienceLevel] = None
    minimum_salary: Optional[float] = Field(default=None, ge=0, le=1e11)
    salary_currency: Optional[str] = Field(default=None, pattern=r"^[A-Za-z]{3}$")
    salary_period: Optional[SalaryPeriod] = None
    excluded_companies: Optional[list[str]] = None
    required_skills: Optional[list[str]] = None
    alerts_enabled: Optional[bool] = None
    alert_min_score: Optional[int] = Field(default=None, ge=0, le=100)

    @field_validator("target_roles", "preferred_locations", "preferred_countries",
                     "excluded_companies", "required_skills")
    @classmethod
    def _lists(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _clean_list(value, max_items=30, max_length=100)

    @field_validator("preferred_workplace_types", "preferred_employment_types")
    @classmethod
    def _dedupe(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return list(dict.fromkeys(value)) if value is not None else None

    @field_validator("salary_currency")
    @classmethod
    def _upper(cls, value: Optional[str]) -> Optional[str]:
        return value.upper() if value else None


class JobPreferenceOut(ORM):
    target_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    preferred_countries: list[str] = Field(default_factory=list)
    preferred_workplace_types: list[str] = Field(default_factory=list)
    preferred_employment_types: list[str] = Field(default_factory=list)
    experience_level: Optional[str] = None
    minimum_salary: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None
    excluded_companies: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    alerts_enabled: bool = False
    alert_min_score: Optional[int] = None
    updated_at: Optional[datetime] = None


class NotificationOut(ORM):
    id: UUID
    type: str
    title: str
    message: Optional[str] = None
    related_job_id: Optional[UUID] = None
    read_at: Optional[datetime] = None
    created_at: datetime


class NotificationListResponse(BaseModel):
    items: list[NotificationOut]
    unread_count: int


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------
class JobSourceCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    provider: str = Field(..., min_length=1, max_length=50)
    configuration: dict[str, Any] = Field(default_factory=dict)
    is_enabled: bool = True
    # None = use the scheduler's global default interval.
    crawl_interval_minutes: Optional[int] = Field(default=None, ge=5, le=10080)


class JobSourceUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    configuration: Optional[dict[str, Any]] = None
    is_enabled: Optional[bool] = None
    crawl_interval_minutes: Optional[int] = Field(default=None, ge=5, le=10080)


class JobSourceOut(ORM):
    id: UUID
    name: str
    provider: str
    source_type: str
    base_url: Optional[str] = None
    configuration: dict[str, Any]
    is_enabled: bool
    last_attempted_at: Optional[datetime] = None
    last_successful_at: Optional[datetime] = None
    last_error_summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    active_jobs: int = 0
    total_jobs: int = 0
    hidden_jobs: int = 0
    stale_days: Optional[int] = None
    crawl_interval_minutes: Optional[int] = None
    next_run_at: Optional[datetime] = None
    # Health / circuit breaker.
    source_status: str = "active"
    consecutive_failures: int = 0
    last_failure_class: Optional[str] = None
    last_failure_at: Optional[datetime] = None
    cooldown_until: Optional[datetime] = None
    needs_manual_intervention: bool = False


class AdminJobOut(ORM):
    id: UUID
    source_id: UUID
    source_name: Optional[str] = None
    title: str
    company_name: str
    application_url: str
    location: Optional[str] = None
    status: str
    is_hidden: bool
    posted_at: Optional[datetime] = None
    first_seen_at: datetime
    last_seen_at: datetime


class AdminJobListResponse(BaseModel):
    items: list[AdminJobOut]
    total: int
    limit: int
    offset: int


class JobVisibilityUpdate(BaseModel):
    is_hidden: bool


class IngestionRunOut(ORM):
    id: UUID
    source_id: UUID
    source_name: Optional[str] = None
    status: str
    trigger: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    records_fetched: int
    records_created: int
    records_updated: int
    records_unchanged: int
    records_skipped: int
    records_expired: int
    error_count: int
    error_summary: Optional[str] = None
    notes: Optional[str] = None
    failure_class: Optional[str] = None
    duration_seconds: Optional[float] = None
    # Admin control of a running run: "paused", "stopping" or None.
    control: Optional[str] = None


class SchedulerSettingsOut(ORM):
    enabled: bool
    interval_minutes: int
    last_run_at: Optional[datetime] = None
    last_run_status: Optional[str] = None
    last_run_summary: Optional[str] = None
    lease_owner: Optional[str] = None      # server currently collecting jobs
    lease_until: Optional[datetime] = None
    engine_online: bool = False             # a scraper engine process is alive
    this_server: Optional[str] = None       # the server answering this request
    r2_bucket: Optional[str] = None         # bucket this server stores descriptions in


class JobCleanupOut(BaseModel):
    enabled: bool
    max_age_days: int
    sweep_minutes: int
    last_run_at: Optional[datetime] = None
    last_summary: Optional[str] = None
    running: bool = False
    #: Jobs that a cleanup at max_age_days would delete right now.
    eligible_count: int
    total_jobs: int


class JobCleanupUpdate(BaseModel):
    enabled: Optional[bool] = None
    max_age_days: Optional[int] = Field(default=None, ge=1, le=3650)


class JobCleanupRun(BaseModel):
    max_age_days: int = Field(..., ge=1, le=3650)


class SchedulerSettingsUpdate(BaseModel):
    enabled: Optional[bool] = None
    interval_minutes: Optional[int] = Field(default=None, ge=5, le=10080)


class CareerSitePreviewRequest(BaseModel):
    career_url: str = Field(..., min_length=4, max_length=1000)
    company_name: str = Field(..., min_length=1, max_length=200)
    max_pages: Optional[int] = Field(default=5, ge=1, le=10)


class CareerSitePreviewJob(BaseModel):
    title: str
    location: Optional[str] = None
    workplace_type: str
    employment_type: Optional[str] = None
    application_url: str
    posted_at: Optional[datetime] = None


class CareerSitePreviewOut(BaseModel):
    career_url: str
    strategy: str
    detected_ats: Optional[str] = None
    detected_board: Optional[str] = None
    total_found: int
    pages_fetched: int
    notes: list[str]
    sample: list[CareerSitePreviewJob]
