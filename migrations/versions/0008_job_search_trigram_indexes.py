"""Trigram indexes for fast ILIKE search on company/title/location.

Revision ID: 0008_job_search_trigram_indexes
Revises: 0007_scheduler_settings
Create Date: 2026-10-27

search_service.py's `filters.company`/`filters.title`/`filters.location`
each run `ILIKE '%x%'` (leading wildcard). Migration 0003's GIN full-text
index covers the combined `q` search but not these separate filters - a
plain B-tree index cannot satisfy a leading-wildcard ILIKE, so without this
each filter forces a sequential scan at full table size (tens of millions
of rows at this project's scale).

pg_trgm GIN indexes make `ILIKE '%x%'` use the index instead. PostgreSQL
only - SQLite (tests) has no trigram support and does not need it at test
scale.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0008_job_search_trigram_indexes"
down_revision: Union[str, None] = "0007_scheduler_settings"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    # pg_trgm is a Postgres-allowlisted "trusted" extension on every major
    # managed provider (Supabase, Neon, RDS); if your DB role lacks CREATE
    # EXTENSION rights, ask the provider/admin to run this line once.
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_jobs_company_name_trgm ON jobs "
        "USING gin (company_name gin_trgm_ops)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_jobs_title_trgm ON jobs "
        "USING gin (title gin_trgm_ops)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_jobs_location_trgm ON jobs "
        "USING gin (location gin_trgm_ops)"
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("DROP INDEX IF EXISTS ix_jobs_location_trgm")
    op.execute("DROP INDEX IF EXISTS ix_jobs_title_trgm")
    op.execute("DROP INDEX IF EXISTS ix_jobs_company_name_trgm")
