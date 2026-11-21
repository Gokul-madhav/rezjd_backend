"""AI orchestration, prompt registry, resume suggestions and source health.

Revision ID: 0010_ai_orchestration
Revises: 0009_job_hidden_flag
Create Date: 2026-11-15

Adds (no existing table is dropped or rewritten):

* ai_prompt_templates / ai_prompt_versions / ai_prompt_assignments /
  ai_prompt_test_runs / ai_prompt_audit_logs   - admin Prompt Studio
* ai_usage_logs, ai_cache_entries                - cost tracking and caching
* resume_suggestions                             - per-suggestion approval state
* system_settings, admin_audit_logs              - admin configuration + audit
* job_sources.last_failure_class / cooldown_until, job_ingestion_runs.failure_class

``job_sources.source_status``, ``consecutive_failures`` and ``last_failure_at``
already exist (0005_source_registry) and are reused by the circuit breaker.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0010_ai_orchestration"
down_revision: Union[str, None] = "0009_job_hidden_flag"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _uuid() -> sa.types.TypeEngine:
    return sa.Uuid(as_uuid=True)


def _created() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    )


def upgrade() -> None:
    op.create_table(
        "ai_prompt_templates",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("workflow_key", sa.String(64), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("description", sa.String(1000), nullable=True),
        _created(),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index(
        "ix_ai_prompt_templates_workflow_key", "ai_prompt_templates", ["workflow_key"], unique=True
    )

    op.create_table(
        "ai_prompt_versions",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("template_id", _uuid(),
                  sa.ForeignKey("ai_prompt_templates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("system_prompt", sa.Text(), nullable=False),
        sa.Column("user_prompt_template", sa.Text(), nullable=False),
        sa.Column("model_config", _json(), nullable=False),
        sa.Column("variables_schema", _json(), nullable=False),
        sa.Column("output_schema", _json(), nullable=True),
        sa.Column("status", sa.String(20), nullable=False, server_default="draft"),
        sa.Column("change_note", sa.String(500), nullable=True),
        sa.Column("created_by", sa.String(128), nullable=True),
        sa.Column("updated_by", sa.String(128), nullable=True),
        _created(),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("template_id", "version_number", name="uq_ai_prompt_versions_template_version"),
        sa.CheckConstraint(
            "status IN ('draft', 'testing', 'active', 'archived')",
            name=op.f("ck_ai_prompt_versions_prompt_version_status_allowed"),
        ),
        sa.CheckConstraint("version_number >= 1", name=op.f("ck_ai_prompt_versions_prompt_version_positive")),
    )
    op.create_index("ix_ai_prompt_versions_template_id", "ai_prompt_versions", ["template_id"])

    op.create_table(
        "ai_prompt_assignments",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("workflow_key", sa.String(64), nullable=False),
        sa.Column("active_version_id", _uuid(),
                  sa.ForeignKey("ai_prompt_versions.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("previous_version_id", _uuid(),
                  sa.ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("updated_by", sa.String(128), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index(
        "ix_ai_prompt_assignments_workflow_key", "ai_prompt_assignments", ["workflow_key"], unique=True
    )

    op.create_table(
        "ai_prompt_test_runs",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("prompt_version_id", _uuid(),
                  sa.ForeignKey("ai_prompt_versions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model", sa.String(80), nullable=False),
        sa.Column("input_meta", _json(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("estimated_cost_usd", sa.Numeric(12, 6), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("success", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("output_valid", sa.Boolean(), nullable=True),
        sa.Column("output_text", sa.Text(), nullable=True),
        sa.Column("error", sa.String(1000), nullable=True),
        sa.Column("created_by", sa.String(128), nullable=True),
        _created(),
    )
    op.create_index("ix_ai_prompt_test_runs_prompt_version_id", "ai_prompt_test_runs", ["prompt_version_id"])

    op.create_table(
        "ai_prompt_audit_logs",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("admin_uid", sa.String(128), nullable=False),
        sa.Column("admin_email", sa.String(320), nullable=True),
        sa.Column("action", sa.String(40), nullable=False),
        sa.Column("workflow_key", sa.String(64), nullable=True),
        sa.Column("prompt_version_id", _uuid(),
                  sa.ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("previous_version_id", _uuid(),
                  sa.ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("new_version_id", _uuid(),
                  sa.ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("detail", _json(), nullable=False),
        _created(),
    )
    op.create_index("ix_ai_prompt_audit_logs_workflow_key", "ai_prompt_audit_logs", ["workflow_key"])
    op.create_index("ix_ai_prompt_audit_logs_created", "ai_prompt_audit_logs", ["created_at"])

    op.create_table(
        "ai_usage_logs",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("firebase_uid", sa.String(128), nullable=True),
        sa.Column("workflow_id", sa.String(64), nullable=True),
        sa.Column("task_type", sa.String(64), nullable=False),
        sa.Column("prompt_version_id", _uuid(),
                  sa.ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("prompt_version_label", sa.String(40), nullable=True),
        sa.Column("model", sa.String(80), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cached_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("estimated_cost_usd", sa.Numeric(12, 6), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("success", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("cache_hit", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("error_class", sa.String(80), nullable=True),
        _created(),
    )
    op.create_index("ix_ai_usage_logs_firebase_uid", "ai_usage_logs", ["firebase_uid"])
    op.create_index("ix_ai_usage_logs_workflow_id", "ai_usage_logs", ["workflow_id"])
    op.create_index("ix_ai_usage_logs_task_type", "ai_usage_logs", ["task_type"])
    op.create_index("ix_ai_usage_logs_created", "ai_usage_logs", ["created_at"])
    op.create_index("ix_ai_usage_logs_task_created", "ai_usage_logs", ["task_type", "created_at"])

    op.create_table(
        "ai_cache_entries",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("cache_key", sa.String(64), nullable=False),
        sa.Column("scope_uid", sa.String(128), nullable=False),
        sa.Column("task_type", sa.String(64), nullable=False),
        sa.Column("payload", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        _created(),
    )
    op.create_index("ix_ai_cache_entries_cache_key", "ai_cache_entries", ["cache_key"], unique=True)
    op.create_index("ix_ai_cache_entries_scope_uid", "ai_cache_entries", ["scope_uid"])
    op.create_index("ix_ai_cache_entries_expires_at", "ai_cache_entries", ["expires_at"])

    op.create_table(
        "resume_suggestions",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("user_id", _uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("resume_id", _uuid(), sa.ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True),
        sa.Column("resume_version_id", _uuid(),
                  sa.ForeignKey("resume_versions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("batch_id", sa.String(64), nullable=False),
        sa.Column("section", sa.String(100), nullable=False),
        sa.Column("suggestion_type", sa.String(20), nullable=False, server_default="rewrite"),
        sa.Column("category", sa.String(60), nullable=True),
        sa.Column("original_text", sa.Text(), nullable=True),
        sa.Column("suggested_text", sa.Text(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=True),
        sa.Column("impact", sa.String(10), nullable=False, server_default="medium"),
        sa.Column("related_keywords", _json(), nullable=False),
        sa.Column("evidence", sa.Text(), nullable=True),
        sa.Column("clarification_question", sa.String(1000), nullable=True),
        sa.Column("validation", _json(), nullable=False),
        sa.Column("status", sa.String(24), nullable=False, server_default="pending"),
        sa.Column("user_edited_text", sa.Text(), nullable=True),
        sa.Column("prompt_version_id", _uuid(),
                  sa.ForeignKey("ai_prompt_versions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("prompt_version_label", sa.String(40), nullable=True),
        _created(),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "status IN ('pending', 'accepted', 'rejected', 'edited', 'needs_clarification')",
            name=op.f("ck_resume_suggestions_resume_suggestion_status_allowed"),
        ),
        sa.CheckConstraint(
            "suggestion_type IN ('rewrite', 'addition', 'structure')",
            name=op.f("ck_resume_suggestions_resume_suggestion_type_allowed"),
        ),
    )
    op.create_index("ix_resume_suggestions_user_id", "resume_suggestions", ["user_id"])
    op.create_index("ix_resume_suggestions_resume_id", "resume_suggestions", ["resume_id"])
    op.create_index("ix_resume_suggestions_batch_id", "resume_suggestions", ["batch_id"])
    op.create_index("ix_resume_suggestions_user_batch", "resume_suggestions", ["user_id", "batch_id"])

    op.create_table(
        "system_settings",
        sa.Column("key", sa.String(100), primary_key=True),
        sa.Column("value", _json(), nullable=False),
        sa.Column("updated_by", sa.String(128), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "admin_audit_logs",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("admin_uid", sa.String(128), nullable=False),
        sa.Column("admin_email", sa.String(320), nullable=True),
        sa.Column("action", sa.String(60), nullable=False),
        sa.Column("target", sa.String(200), nullable=True),
        sa.Column("detail", _json(), nullable=False),
        _created(),
    )
    op.create_index("ix_admin_audit_logs_action", "admin_audit_logs", ["action"])
    op.create_index("ix_admin_audit_logs_created", "admin_audit_logs", ["created_at"])

    with op.batch_alter_table("job_sources") as batch:
        batch.add_column(sa.Column("last_failure_class", sa.String(40), nullable=True))
        batch.add_column(sa.Column("cooldown_until", sa.DateTime(timezone=True), nullable=True))
    with op.batch_alter_table("job_ingestion_runs") as batch:
        batch.add_column(sa.Column("failure_class", sa.String(40), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("job_ingestion_runs") as batch:
        batch.drop_column("failure_class")
    with op.batch_alter_table("job_sources") as batch:
        batch.drop_column("cooldown_until")
        batch.drop_column("last_failure_class")
    for table in (
        "admin_audit_logs", "system_settings", "resume_suggestions", "ai_cache_entries",
        "ai_usage_logs", "ai_prompt_audit_logs", "ai_prompt_test_runs",
        "ai_prompt_assignments", "ai_prompt_versions", "ai_prompt_templates",
    ):
        op.drop_table(table)
