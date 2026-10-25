"""Career-site sources: collection notes on ingestion runs.

Revision ID: 0004_career_sites
Revises: 0003_job_intelligence
Create Date: 2026-10-24

Career-website sources reuse ``job_sources`` (provider ``career_site``);
only the run notes column is new.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_career_sites"
down_revision: Union[str, None] = "0003_job_intelligence"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("job_ingestion_runs") as batch:
        batch.add_column(sa.Column("notes", sa.String(length=4000), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("job_ingestion_runs") as batch:
        batch.drop_column("notes")
