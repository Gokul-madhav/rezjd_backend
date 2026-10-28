"""Job description HTML offload to object storage (Cloudflare R2).

Revision ID: 0006_job_description_storage
Revises: 0005_source_registry
Create Date: 2026-10-27

Adds ``jobs.description_html_r2_key``, pointing to the HTML body in R2 when
object storage is configured. ``jobs.description`` remains as the inline
fallback (R2 disabled, or a given upload failed); ``description_text`` is
unaffected and always stays in Postgres.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0006_job_description_storage"
down_revision: Union[str, None] = "0005_source_registry"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("jobs") as batch:
        batch.add_column(sa.Column("description_html_r2_key", sa.String(length=300), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("jobs") as batch:
        batch.drop_column("description_html_r2_key")
