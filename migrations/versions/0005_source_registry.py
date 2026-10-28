"""Source registry columns and job_change_history (historical - recreated).

Revision ID: 0005_source_registry
Revises: 0004_career_sites
Create Date: 2026-10-25

This migration was originally part of a job-source discovery/registry
feature that was later reverted from the codebase (ats_connectors.py,
discovery_service.py, source_registry additions). The ORIGINAL migration
file was deleted along with that code - but it had already been applied
to the live database before the revert, so the schema below is real and
in use; deleting the file only broke Alembic's ability to track the
history, it did not undo the schema change.

This file recreates that migration to exactly match what is actually live
(verified directly against information_schema/pg_indexes/pg_constraint),
so `alembic current`/`upgrade`/`downgrade` work again. The current ORM
models (app/db/job_models.py) do not reference these columns/table - they
are inert, unused extra schema, not read or written by current code. The
downgrade() path is implemented for real so this drift can be cleanly
removed later if desired, rather than leaving it as permanent cruft.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005_source_registry"
down_revision: Union[str, None] = "0004_career_sites"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("job_sources") as batch:
        batch.add_column(sa.Column(
            "source_status", sa.String(length=30), nullable=False, server_default="active"
        ))
        batch.add_column(sa.Column("company_domain", sa.String(length=253), nullable=True))
        batch.add_column(sa.Column("career_page_url", sa.String(length=1000), nullable=True))
        batch.add_column(sa.Column("country", sa.String(length=120), nullable=True))
        batch.add_column(sa.Column("discovery_method", sa.String(length=50), nullable=True))
        batch.add_column(sa.Column(
            "terms_review_status", sa.String(length=20), nullable=False, server_default="not_reviewed"
        ))
        batch.add_column(sa.Column(
            "robots_review_status", sa.String(length=20), nullable=False, server_default="not_checked"
        ))
        batch.add_column(sa.Column("reviewed_by", sa.String(length=200), nullable=True))
        batch.add_column(sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("crawl_interval_minutes", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("next_run_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("last_failure_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column(
            "consecutive_failures", sa.Integer(), nullable=False, server_default="0"
        ))
        batch.add_column(sa.Column("error_count", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("jobs_discovered", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column("jobs_imported", sa.Integer(), nullable=False, server_default="0"))
        batch.add_column(sa.Column(
            "discovery_evidence", sa.JSON(), nullable=False, server_default="{}"
        ))
        batch.create_index("ix_job_sources_company_domain", ["company_domain"])
        batch.create_index("ix_job_sources_status_next_run", ["source_status", "next_run_at"])
        batch.create_check_constraint(
            "source_status_allowed",
            "source_status IN ('discovered', 'pending_review', 'active', "
            "'temporarily_unavailable', 'blocked', 'disabled')",
        )
        batch.create_check_constraint(
            "source_terms_review_allowed",
            "terms_review_status IN ('not_reviewed', 'approved', 'rejected')",
        )
        batch.create_check_constraint(
            "source_robots_review_allowed",
            "robots_review_status IN ('not_checked', 'allowed', 'disallowed', 'not_applicable')",
        )

    op.create_table(
        "job_change_history",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("job_id", sa.Uuid(as_uuid=True),
                  sa.ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("source_id", sa.Uuid(as_uuid=True),
                  sa.ForeignKey("job_sources.id", ondelete="SET NULL"), nullable=True),
        sa.Column("run_id", sa.Uuid(as_uuid=True),
                  sa.ForeignKey("job_ingestion_runs.id", ondelete="SET NULL"), nullable=True),
        sa.Column("change_type", sa.String(length=20), nullable=False),
        sa.Column("changes", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "change_type IN ('created', 'updated', 'status')", name="job_change_type_allowed"
        ),
    )
    op.create_index(
        "ix_job_change_history_job_changed", "job_change_history", ["job_id", "changed_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_job_change_history_job_changed", table_name="job_change_history")
    op.drop_table("job_change_history")
    with op.batch_alter_table("job_sources") as batch:
        batch.drop_constraint("source_robots_review_allowed", type_="check")
        batch.drop_constraint("source_terms_review_allowed", type_="check")
        batch.drop_constraint("source_status_allowed", type_="check")
        batch.drop_index("ix_job_sources_status_next_run")
        batch.drop_index("ix_job_sources_company_domain")
        for col in (
            "discovery_evidence", "jobs_imported", "jobs_discovered", "error_count",
            "consecutive_failures", "last_failure_at", "next_run_at", "crawl_interval_minutes",
            "reviewed_at", "reviewed_by", "robots_review_status", "terms_review_status",
            "discovery_method", "country", "career_page_url", "company_domain", "source_status",
        ):
            batch.drop_column(col)
