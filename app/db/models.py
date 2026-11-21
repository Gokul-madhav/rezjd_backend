"""SQLAlchemy models for the Phase 1 Career Workspace.

All tables use UUID primary keys, timezone-aware UTC timestamps and explicit
foreign keys.  Every user-owned row carries ``user_id`` so ownership can be
enforced in a single, auditable query filter instead of trusting client input.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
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
)


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Application-side user keyed by the verified Firebase UID.

    Email is a mutable contact attribute, never an identity key.
    """

    __tablename__ = "users"

    firebase_uid: Mapped[str] = mapped_column(
        String(128), nullable=False, unique=True, index=True
    )
    email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)

    career_profile: Mapped[Optional["CareerProfile"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    educations: Mapped[list["Education"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    experiences: Mapped[list["Experience"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    user_skills: Mapped[list["UserSkill"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    projects: Mapped[list["Project"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    resumes: Mapped[list["Resume"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )


class CareerProfile(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "career_profiles"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )
    full_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    professional_title: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    phone: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    location: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    professional_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    linkedin_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    github_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    portfolio_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    target_roles: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    preferred_locations: Mapped[list] = mapped_column(
        json_type(), nullable=False, default=list
    )
    years_of_experience: Mapped[Optional[Decimal]] = mapped_column(
        Numeric(4, 1), nullable=True
    )
    certifications: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    awards: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    languages: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    interests: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)

    user: Mapped["User"] = relationship(back_populates="career_profile")

    __table_args__ = (
        CheckConstraint(
            "years_of_experience IS NULL OR "
            "(years_of_experience >= 0 AND years_of_experience <= 80)",
            name="years_of_experience_range",
        ),
    )


class Education(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "educations"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    institution: Mapped[str] = mapped_column(String(200), nullable=False)
    degree: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    field_of_study: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    start_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    end_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    is_current: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    grade: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    display_order: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    user: Mapped["User"] = relationship(back_populates="educations")

    __table_args__ = (
        Index("ix_educations_user_order", "user_id", "display_order"),
        CheckConstraint(
            "end_date IS NULL OR start_date IS NULL OR end_date >= start_date",
            name="education_date_order",
        ),
        CheckConstraint(
            "is_current = false OR end_date IS NULL",
            name="education_current_no_end_date",
        ),
    )


class Experience(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "experiences"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    company_name: Mapped[str] = mapped_column(String(200), nullable=False)
    job_title: Mapped[str] = mapped_column(String(200), nullable=False)
    employment_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    location: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    start_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    end_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    is_current: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    achievements: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    display_order: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    user: Mapped["User"] = relationship(back_populates="experiences")

    __table_args__ = (
        Index("ix_experiences_user_order", "user_id", "display_order"),
        CheckConstraint(
            "end_date IS NULL OR start_date IS NULL OR end_date >= start_date",
            name="experience_date_order",
        ),
        CheckConstraint(
            "is_current = false OR end_date IS NULL",
            name="experience_current_no_end_date",
        ),
    )


class Skill(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Reusable, normalized skill catalog shared by all users."""

    __tablename__ = "skills"

    name: Mapped[str] = mapped_column(String(100), nullable=False)
    normalized_name: Mapped[str] = mapped_column(
        String(100), nullable=False, unique=True, index=True
    )
    category: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    user_skills: Mapped[list["UserSkill"]] = relationship(
        back_populates="skill", cascade="all, delete-orphan", passive_deletes=True
    )


class UserSkill(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "user_skills"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    skill_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("skills.id", ondelete="CASCADE"), nullable=False, index=True
    )
    proficiency_level: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    years_of_experience: Mapped[Optional[Decimal]] = mapped_column(
        Numeric(4, 1), nullable=True
    )

    user: Mapped["User"] = relationship(back_populates="user_skills")
    skill: Mapped["Skill"] = relationship(back_populates="user_skills")

    __table_args__ = (
        UniqueConstraint("user_id", "skill_id", name="uq_user_skills_user_skill"),
        CheckConstraint(
            "years_of_experience IS NULL OR "
            "(years_of_experience >= 0 AND years_of_experience <= 80)",
            name="user_skill_years_range",
        ),
    )


class Project(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "projects"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    problem_statement: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    technologies: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    repository_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    live_demo_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    role: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    start_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    end_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    is_current: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    achievements: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    display_order: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    user: Mapped["User"] = relationship(back_populates="projects")

    __table_args__ = (
        Index("ix_projects_user_order", "user_id", "display_order"),
        CheckConstraint(
            "end_date IS NULL OR start_date IS NULL OR end_date >= start_date",
            name="project_date_order",
        ),
        CheckConstraint(
            "is_current = false OR end_date IS NULL",
            name="project_current_no_end_date",
        ),
    )


class Resume(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Metadata for a generated or tracked resume.

    PDF bytes are never stored here.  PDFs are compiled and delivered by the
    existing on-demand pipeline.
    """

    __tablename__ = "resumes"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    target_role: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    target_company: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    source_resume_filename: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )
    job_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="active", server_default="active"
    )

    user: Mapped["User"] = relationship(back_populates="resumes")
    versions: Mapped[list["ResumeVersion"]] = relationship(
        back_populates="resume",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ResumeVersion.version_number",
    )

    __table_args__ = (
        Index("ix_resumes_user_created", "user_id", "created_at"),
        CheckConstraint(
            "status IN ('active', 'archived')", name="resume_status_allowed"
        ),
    )


class ResumeVersion(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Immutable snapshot metadata for one successful generation."""

    __tablename__ = "resume_versions"

    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    template_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    latex_source: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pdf_storage_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    content_snapshot: Mapped[Optional[dict]] = mapped_column(json_type(), nullable=True)
    ats_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    job_match_score: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    generation_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="succeeded", server_default="succeeded"
    )
    generation_error: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)

    resume: Mapped["Resume"] = relationship(back_populates="versions")

    __table_args__ = (
        UniqueConstraint(
            "resume_id", "version_number", name="uq_resume_versions_resume_version"
        ),
        Index("ix_resume_versions_resume_created", "resume_id", "created_at"),
        CheckConstraint("version_number >= 1", name="resume_version_positive"),
        CheckConstraint(
            "ats_score IS NULL OR (ats_score >= 0 AND ats_score <= 100)",
            name="resume_version_ats_range",
        ),
        CheckConstraint(
            "job_match_score IS NULL OR (job_match_score >= 0 AND job_match_score <= 100)",
            name="resume_version_match_range",
        ),
        CheckConstraint(
            "generation_status IN ('succeeded', 'failed')",
            name="resume_version_status_allowed",
        ),
    )


# Phase 2 models live in a separate module; importing them here registers the
# tables on Base.metadata for Alembic and the test-suite.
from app.db.job_models import (  # noqa: E402,F401
    Job,
    JobIngestionRun,
    JobMatch,
    JobPreference,
    JobSkill,
    JobSource,
    Notification,
    SavedJob,
    SchedulerSetting,
)

# AI orchestration models (prompt registry, usage, cache, suggestions).
from app.db.ai_models import (  # noqa: E402,F401
    AdminAuditLog,
    AICacheEntry,
    AIPromptAssignment,
    AIPromptAuditLog,
    AIPromptTemplate,
    AIPromptTestRun,
    AIPromptVersion,
    AIUsageLog,
    ResumeSuggestion,
    SystemSetting,
)
