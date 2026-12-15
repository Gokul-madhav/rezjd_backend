"""Pydantic schemas for the Phase 1 Career Workspace API."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


def _clean_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _clean_list(values: Optional[list[str]], *, max_items: int, max_length: int) -> Optional[list[str]]:
    if values is None:
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text:
            continue
        if len(text) > max_length:
            raise ValueError(f"Each entry must be at most {max_length} characters.")
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    if len(cleaned) > max_items:
        raise ValueError(f"At most {max_items} entries are allowed.")
    return cleaned


def _normalize_url(value: Optional[str]) -> Optional[str]:
    cleaned = _clean_text(value)
    if not cleaned:
        return None
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned
    if len(cleaned) > 500:
        raise ValueError("URL must be at most 500 characters.")
    return cleaned


# ---------------------------------------------------------------------------
# Career profile
# ---------------------------------------------------------------------------
class CareerProfileUpdate(BaseModel):
    """Create-or-update payload.

    All fields are optional so ``PUT`` can also perform a safe partial update
    (omitted fields are left untouched).  Empty strings are stored as NULL.
    """

    full_name: Optional[str] = Field(default=None, max_length=200)
    professional_title: Optional[str] = Field(default=None, max_length=200)
    email: Optional[str] = Field(default=None, max_length=320)
    phone: Optional[str] = Field(default=None, max_length=50)
    location: Optional[str] = Field(default=None, max_length=200)
    professional_summary: Optional[str] = Field(default=None, max_length=8000)
    linkedin_url: Optional[str] = Field(default=None, max_length=500)
    github_url: Optional[str] = Field(default=None, max_length=500)
    portfolio_url: Optional[str] = Field(default=None, max_length=500)
    target_roles: Optional[list[str]] = None
    preferred_locations: Optional[list[str]] = None
    years_of_experience: Optional[float] = Field(default=None, ge=0, le=80)
    certifications: Optional[list[str]] = None
    awards: Optional[list[str]] = None
    languages: Optional[list[str]] = None
    interests: Optional[list[str]] = None

    @field_validator("certifications", "awards")
    @classmethod
    def _long_lists(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _clean_list(value, max_items=50, max_length=500)

    @field_validator("languages", "interests")
    @classmethod
    def _short_lists(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _clean_list(value, max_items=30, max_length=100)

    @field_validator(
        "full_name",
        "professional_title",
        "email",
        "phone",
        "location",
        "professional_summary",
    )
    @classmethod
    def _strip_text(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)

    @field_validator("email")
    @classmethod
    def _valid_email(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if "@" not in value or value.startswith("@") or value.endswith("@") or len(value) < 3:
            raise ValueError("Enter a valid email address.")
        return value

    @field_validator("linkedin_url", "github_url", "portfolio_url")
    @classmethod
    def _url(cls, value: Optional[str]) -> Optional[str]:
        return _normalize_url(value)

    @field_validator("target_roles")
    @classmethod
    def _roles(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _clean_list(value, max_items=20, max_length=100)

    @field_validator("preferred_locations")
    @classmethod
    def _locations(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _clean_list(value, max_items=20, max_length=100)


class CareerProfileOut(ORMModel):
    id: UUID
    user_id: UUID
    full_name: Optional[str] = None
    professional_title: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    professional_summary: Optional[str] = None
    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    portfolio_url: Optional[str] = None
    target_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    years_of_experience: Optional[float] = None
    certifications: list[str] = Field(default_factory=list)
    awards: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class ProfileCompletionOut(BaseModel):
    percentage: int = Field(..., ge=0, le=100)
    total_fields: int
    completed_fields: list[str]
    missing_fields: list[str]
    has_profile: bool
    counts: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Education
# ---------------------------------------------------------------------------
class EducationCreate(BaseModel):
    institution: str = Field(..., min_length=1, max_length=200)
    degree: Optional[str] = Field(default=None, max_length=200)
    field_of_study: Optional[str] = Field(default=None, max_length=200)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: bool = False
    grade: Optional[str] = Field(default=None, max_length=100)
    description: Optional[str] = Field(default=None, max_length=4000)
    display_order: int = Field(default=0, ge=0, le=10000)

    @field_validator("institution", "degree", "field_of_study", "grade", "description")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)

    @model_validator(mode="after")
    def _dates(self):
        validate_date_range(self.start_date, self.end_date, self.is_current)
        return self


class EducationUpdate(BaseModel):
    institution: Optional[str] = Field(default=None, min_length=1, max_length=200)
    degree: Optional[str] = Field(default=None, max_length=200)
    field_of_study: Optional[str] = Field(default=None, max_length=200)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: Optional[bool] = None
    grade: Optional[str] = Field(default=None, max_length=100)
    description: Optional[str] = Field(default=None, max_length=4000)
    display_order: Optional[int] = Field(default=None, ge=0, le=10000)

    @field_validator("institution", "degree", "field_of_study", "grade", "description")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)


class EducationOut(ORMModel):
    id: UUID
    user_id: UUID
    institution: str
    degree: Optional[str] = None
    field_of_study: Optional[str] = None
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: bool
    grade: Optional[str] = None
    description: Optional[str] = None
    display_order: int
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# Experience
# ---------------------------------------------------------------------------
class ExperienceCreate(BaseModel):
    company_name: str = Field(..., min_length=1, max_length=200)
    job_title: str = Field(..., min_length=1, max_length=200)
    employment_type: Optional[str] = Field(default=None, max_length=50)
    location: Optional[str] = Field(default=None, max_length=200)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: bool = False
    description: Optional[str] = Field(default=None, max_length=8000)
    achievements: list[str] = Field(default_factory=list, max_length=30)
    display_order: int = Field(default=0, ge=0, le=10000)

    @field_validator("company_name", "job_title", "employment_type", "location", "description")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)

    @field_validator("achievements")
    @classmethod
    def _achievements(cls, value: list[str]) -> list[str]:
        return _clean_list(value, max_items=30, max_length=1000) or []

    @model_validator(mode="after")
    def _dates(self):
        validate_date_range(self.start_date, self.end_date, self.is_current)
        return self


class ExperienceUpdate(BaseModel):
    company_name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    job_title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    employment_type: Optional[str] = Field(default=None, max_length=50)
    location: Optional[str] = Field(default=None, max_length=200)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: Optional[bool] = None
    description: Optional[str] = Field(default=None, max_length=8000)
    achievements: Optional[list[str]] = Field(default=None, max_length=30)
    display_order: Optional[int] = Field(default=None, ge=0, le=10000)

    @field_validator("company_name", "job_title", "employment_type", "location", "description")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)

    @field_validator("achievements")
    @classmethod
    def _achievements(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _clean_list(value, max_items=30, max_length=1000)


class ExperienceOut(ORMModel):
    id: UUID
    user_id: UUID
    company_name: str
    job_title: str
    employment_type: Optional[str] = None
    location: Optional[str] = None
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: bool
    description: Optional[str] = None
    achievements: list[str] = Field(default_factory=list)
    display_order: int
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------
class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = Field(default=None, max_length=8000)
    problem_statement: Optional[str] = Field(default=None, max_length=4000)
    technologies: list[str] = Field(default_factory=list, max_length=40)
    repository_url: Optional[str] = Field(default=None, max_length=500)
    live_demo_url: Optional[str] = Field(default=None, max_length=500)
    role: Optional[str] = Field(default=None, max_length=200)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: bool = False
    achievements: list[str] = Field(default_factory=list, max_length=30)
    display_order: int = Field(default=0, ge=0, le=10000)

    @field_validator("name", "description", "problem_statement", "role")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)

    @field_validator("technologies")
    @classmethod
    def _technologies(cls, value: list[str]) -> list[str]:
        return _clean_list(value, max_items=40, max_length=100) or []

    @field_validator("achievements")
    @classmethod
    def _achievements(cls, value: list[str]) -> list[str]:
        return _clean_list(value, max_items=30, max_length=1000) or []

    @field_validator("repository_url", "live_demo_url")
    @classmethod
    def _url(cls, value: Optional[str]) -> Optional[str]:
        return _normalize_url(value)

    @model_validator(mode="after")
    def _dates(self):
        validate_date_range(self.start_date, self.end_date, self.is_current)
        return self


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = Field(default=None, max_length=8000)
    problem_statement: Optional[str] = Field(default=None, max_length=4000)
    technologies: Optional[list[str]] = Field(default=None, max_length=40)
    repository_url: Optional[str] = Field(default=None, max_length=500)
    live_demo_url: Optional[str] = Field(default=None, max_length=500)
    role: Optional[str] = Field(default=None, max_length=200)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: Optional[bool] = None
    achievements: Optional[list[str]] = Field(default=None, max_length=30)
    display_order: Optional[int] = Field(default=None, ge=0, le=10000)

    @field_validator("name", "description", "problem_statement", "role")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)

    @field_validator("technologies")
    @classmethod
    def _technologies(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _clean_list(value, max_items=40, max_length=100)

    @field_validator("achievements")
    @classmethod
    def _achievements(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _clean_list(value, max_items=30, max_length=1000)

    @field_validator("repository_url", "live_demo_url")
    @classmethod
    def _url(cls, value: Optional[str]) -> Optional[str]:
        return _normalize_url(value)


class ProjectOut(ORMModel):
    id: UUID
    user_id: UUID
    name: str
    description: Optional[str] = None
    problem_statement: Optional[str] = None
    technologies: list[str] = Field(default_factory=list)
    repository_url: Optional[str] = None
    live_demo_url: Optional[str] = None
    role: Optional[str] = None
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    is_current: bool
    achievements: list[str] = Field(default_factory=list)
    display_order: int
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
class SkillOut(ORMModel):
    id: UUID
    name: str
    normalized_name: str
    category: Optional[str] = None
    created_at: datetime


class UserSkillCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    category: Optional[str] = Field(default=None, max_length=100)
    proficiency_level: Optional[str] = Field(default=None, max_length=50)
    years_of_experience: Optional[float] = Field(default=None, ge=0, le=80)

    @field_validator("name", "category", "proficiency_level")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)


class UserSkillUpdate(BaseModel):
    proficiency_level: Optional[str] = Field(default=None, max_length=50)
    years_of_experience: Optional[float] = Field(default=None, ge=0, le=80)

    @field_validator("proficiency_level")
    @classmethod
    def _strip(cls, value: Optional[str]) -> Optional[str]:
        return _clean_text(value)


class UserSkillOut(ORMModel):
    id: UUID
    user_id: UUID
    skill_id: UUID
    proficiency_level: Optional[str] = None
    years_of_experience: Optional[float] = None
    created_at: datetime
    skill: SkillOut


# ---------------------------------------------------------------------------
# Resume workspace
# ---------------------------------------------------------------------------
class ResumeOut(ORMModel):
    id: UUID
    user_id: UUID
    title: str
    target_role: Optional[str] = None
    target_company: Optional[str] = None
    source_resume_filename: Optional[str] = None
    status: str
    created_at: datetime
    updated_at: datetime
    version_count: int = 0
    latest_template_id: Optional[str] = None
    latest_ats_score: Optional[int] = None
    latest_job_match_score: Optional[int] = None


class ResumeDetailOut(ResumeOut):
    job_description: Optional[str] = None


class LatestResumeTextOut(BaseModel):
    """The newest generated resume as plain text, ready to tailor again."""

    resume_id: UUID
    title: str
    target_role: Optional[str] = None
    target_company: Optional[str] = None
    version_number: int
    created_at: datetime
    text: str


class ResumeVersionSummaryOut(ORMModel):
    id: UUID
    resume_id: UUID
    user_id: UUID
    version_number: int
    template_id: Optional[str] = None
    pdf_storage_key: Optional[str] = None
    content_snapshot: Optional[dict[str, Any]] = None
    ats_score: Optional[int] = None
    job_match_score: Optional[int] = None
    generation_status: str
    generation_error: Optional[str] = None
    created_at: datetime


class ResumeVersionOut(ResumeVersionSummaryOut):
    latex_source: Optional[str] = None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def validate_date_range(
    start_date: Optional[date], end_date: Optional[date], is_current: bool
) -> None:
    if is_current and end_date is not None:
        raise ValueError("An ongoing entry cannot have an end date.")
    if start_date and end_date and end_date < start_date:
        raise ValueError("End date cannot be earlier than start date.")
