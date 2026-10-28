"""Admin-only job visibility override (is_hidden).

Revision ID: 0009_job_hidden_flag
Revises: 0008_job_search_trigram_indexes
Create Date: 2026-10-28

Lets an admin hide a job from every user-facing listing/search/match without
deleting it, distinct from `status` (which reflects the source's own
posting lifecycle). Not touched by re-ingestion.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0009_job_hidden_flag"
down_revision: Union[str, None] = "0008_job_search_trigram_indexes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("jobs") as batch:
        batch.add_column(sa.Column("is_hidden", sa.Boolean(), nullable=False, server_default="false"))


def downgrade() -> None:
    with op.batch_alter_table("jobs") as batch:
        batch.drop_column("is_hidden")
