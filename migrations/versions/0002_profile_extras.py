"""Add certifications, awards, languages and interests to career profiles.

Revision ID: 0002_profile_extras
Revises: 0001_initial
Create Date: 2026-10-24
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0002_profile_extras"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

json_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
_COLUMNS = ("certifications", "awards", "languages", "interests")


def upgrade() -> None:
    with op.batch_alter_table("career_profiles") as batch:
        for name in _COLUMNS:
            batch.add_column(
                sa.Column(name, json_type, server_default=sa.text("'[]'"), nullable=False)
            )


def downgrade() -> None:
    with op.batch_alter_table("career_profiles") as batch:
        for name in reversed(_COLUMNS):
            batch.drop_column(name)
