"""SQLAlchemy models for AI orchestration.

* Prompt registry: templates -> immutable versions -> one active assignment
  per workflow, plus test runs and an audit trail.
* AI usage log: one row per logical model task (tokens, estimated cost).
* AI cache: user-scoped reusable outputs keyed by input/prompt/model hash.
* Resume suggestions: per-suggestion approval state.
* System settings: small admin-editable key/value store (pricing, limits,
  feature flags).
"""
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

PROMPT_STATUSES = ("draft", "testing", "active", "archived")
SUGGESTION_STATUSES = ("pending", "accepted", "rejected", "edited", "needs_clarification")
SUGGESTION_TYPES = ("rewrite", "addition", "structure")


class AIPromptTemplate(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """One row per AI workflow step (e.g. ``resume_analysis``)."""

    __tablename__ = "ai_prompt_templates"

    workflow_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)

    versions: Mapped[list["AIPromptVersion"]] = relationship(
        back_populates="template", cascade="all, delete-orphan", passive_deletes=True,
        order_by="AIPromptVersion.version_number",
    )


class AIPromptVersion(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Immutable once it leaves ``draft``: edits create a new version."""

    __tablename__ = "ai_prompt_versions"

    template_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ai_prompt_templates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    user_prompt_template: Mapped[str] = mapped_column(Text, nullable=False)
    # {"model", "fallback_model", "temperature", "max_output_tokens",
    #  "max_input_chars", "timeout_seconds", "max_retries", "cache_ttl_seconds",
    #  "json_mode", "options": {...}}
    model_config_json: Mapped[dict] = mapped_column(
        "model_config", json_type(), nullable=False, default=dict
    )
    variables_schema: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    output_schema: Mapped[Optional[dict]] = mapped_column(json_type(), nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="draft", server_default="draft"
    )
    change_note: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    created_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    updated_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    template: Mapped["AIPromptTemplate"] = relationship(back_populates="versions")

    __table_args__ = (
        UniqueConstraint("template_id", "version_number", name="uq_ai_prompt_versions_template_version"),
        CheckConstraint(
            "status IN ('draft', 'testing', 'active', 'archived')", name="prompt_version_status_allowed"
        ),
        CheckConstraint("version_number >= 1", name="prompt_version_positive"),
    )


class AIPromptAssignment(UUIDPrimaryKeyMixin, Base):
    """Which prompt version a workflow resolves at execution time."""

    __tablename__ = "ai_prompt_assignments"

    workflow_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    active_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ai_prompt_versions.id", ondelete="RESTRICT"), nullable=False
    )
    # The version that was active before the last activation (rollback target).
    previous_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True
    )
    updated_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class AIPromptTestRun(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "ai_prompt_test_runs"

    prompt_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("ai_prompt_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model: Mapped[str] = mapped_column(String(80), nullable=False)
    # Variable names and sizes only - never the raw test input.
    input_meta: Mapped[dict] = mapped_column(json_type(), nullable=False, default=dict)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost_usd: Mapped[Optional[Decimal]] = mapped_column(Numeric(12, 6), nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    output_valid: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    output_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)
    created_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)


class AIPromptAuditLog(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "ai_prompt_audit_logs"

    admin_uid: Mapped[str] = mapped_column(String(128), nullable=False)
    admin_email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    action: Mapped[str] = mapped_column(String(40), nullable=False)
    workflow_key: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    prompt_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True
    )
    previous_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True
    )
    new_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True
    )
    detail: Mapped[dict] = mapped_column(json_type(), nullable=False, default=dict)

    __table_args__ = (Index("ix_ai_prompt_audit_logs_created", "created_at"),)


class AIUsageLog(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """One row per logical AI task (including cache hits and failures)."""

    __tablename__ = "ai_usage_logs"

    firebase_uid: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    # Groups every task of one resume flow (the analysis operation id).
    workflow_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    task_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    prompt_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True
    )
    # Human label kept even if the version row is deleted, e.g. "v3" or "builtin-1".
    prompt_version_label: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    model: Mapped[str] = mapped_column(String(80), nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cached_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Estimated from the configured price table; never a provider invoice.
    estimated_cost_usd: Mapped[Optional[Decimal]] = mapped_column(Numeric(12, 6), nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error_class: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)

    __table_args__ = (
        Index("ix_ai_usage_logs_created", "created_at"),
        Index("ix_ai_usage_logs_task_created", "task_type", "created_at"),
    )


class AICacheEntry(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Reusable model output. Always scoped to one user (never shared)."""

    __tablename__ = "ai_cache_entries"

    cache_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    scope_uid: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    task_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[str] = mapped_column(Text, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)


class ResumeSuggestion(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "resume_suggestions"

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    resume_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True, index=True
    )
    resume_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("resume_versions.id", ondelete="SET NULL"), nullable=True
    )
    # Groups the suggestions produced by one generation (one resume flow).
    batch_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    section: Mapped[str] = mapped_column(String(100), nullable=False)
    suggestion_type: Mapped[str] = mapped_column(String(20), nullable=False, default="rewrite")
    category: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    original_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    suggested_text: Mapped[str] = mapped_column(Text, nullable=False)
    explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    impact: Mapped[str] = mapped_column(String(10), nullable=False, default="medium")
    related_keywords: Mapped[list] = mapped_column(json_type(), nullable=False, default=list)
    # The user's own words this suggestion is grounded in (answer excerpt).
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    clarification_question: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)
    # Deterministic check results: {"status": "...", "flags": [...]}.
    validation: Mapped[dict] = mapped_column(json_type(), nullable=False, default=dict)
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="pending", server_default="pending"
    )
    user_edited_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    prompt_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True
    )
    prompt_version_label: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)

    __table_args__ = (
        Index("ix_resume_suggestions_user_batch", "user_id", "batch_id"),
        CheckConstraint(
            "status IN ('pending', 'accepted', 'rejected', 'edited', 'needs_clarification')",
            name="resume_suggestion_status_allowed",
        ),
        CheckConstraint(
            "suggestion_type IN ('rewrite', 'addition', 'structure')",
            name="resume_suggestion_type_allowed",
        ),
    )


class SystemSetting(Base):
    """Admin-editable configuration (never secrets)."""

    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[dict] = mapped_column(json_type(), nullable=False, default=dict)
    updated_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class AdminAuditLog(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Audit trail for sensitive admin actions outside the prompt registry."""

    __tablename__ = "admin_audit_logs"

    admin_uid: Mapped[str] = mapped_column(String(128), nullable=False)
    admin_email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    action: Mapped[str] = mapped_column(String(60), nullable=False, index=True)
    target: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    detail: Mapped[dict] = mapped_column(json_type(), nullable=False, default=dict)

    __table_args__ = (Index("ix_admin_audit_logs_created", "created_at"),)
