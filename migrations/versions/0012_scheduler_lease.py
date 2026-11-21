"""Single-collector lease on scheduler_settings.

Revision ID: 0012_scheduler_lease
Revises: 0011_job_cleanup_settings
Create Date: 2026-11-21

Only the server process holding a fresh lease runs scheduled scrapes, so two
deployments sharing one database cannot collect jobs at the same time.
Additive only - no existing data changes.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0012_scheduler_lease"
down_revision: Union[str, None] = "0011_job_cleanup_settings"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("scheduler_settings") as batch:
        batch.add_column(sa.Column("lease_owner", sa.String(length=200), nullable=True))
        batch.add_column(sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("scheduler_settings") as batch:
        batch.drop_column("lease_until")
        batch.drop_column("lease_owner")
