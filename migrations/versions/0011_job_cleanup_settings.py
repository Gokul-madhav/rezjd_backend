"""Admin-controlled old-job cleanup settings on scheduler_settings.

Revision ID: 0011_job_cleanup_settings
Revises: 0010_ai_orchestration
Create Date: 2026-11-20

Adds the auto-delete switch (off by default), its age threshold in days, and
the last cleanup's time/result. Additive only - no existing data changes.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0011_job_cleanup_settings"
down_revision: Union[str, None] = "0010_ai_orchestration"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("scheduler_settings") as batch:
        batch.add_column(sa.Column("cleanup_enabled", sa.Boolean(), nullable=False, server_default="false"))
        batch.add_column(sa.Column("cleanup_max_age_days", sa.Integer(), nullable=False, server_default="7"))
        batch.add_column(sa.Column("cleanup_last_run_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("cleanup_last_summary", sa.String(length=500), nullable=True))
        batch.create_check_constraint(
            "scheduler_cleanup_days_range", "cleanup_max_age_days >= 1 AND cleanup_max_age_days <= 3650"
        )


def downgrade() -> None:
    with op.batch_alter_table("scheduler_settings") as batch:
        batch.drop_constraint("scheduler_cleanup_days_range", type_="check")
        batch.drop_column("cleanup_last_summary")
        batch.drop_column("cleanup_last_run_at")
        batch.drop_column("cleanup_max_age_days")
        batch.drop_column("cleanup_enabled")
