"""Close Supabase's public data API to every application table.

Revision ID: 0013_lock_public_api
Revises: 0012_scheduler_lease
Create Date: 2026-12-15

Supabase publishes the ``public`` schema over HTTPS for the ``anon`` and
``authenticated`` roles, and tables created by migrations are readable and
writable there by default. RezJd never uses that API: the backend connects as
the table owner, which row level security does not restrict.

This turns row level security on with no policies (deny everything) and removes
the grants, now and for tables created later. No data changes. On databases
without those roles (local PostgreSQL) only row level security is switched on;
on SQLite nothing happens.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0013_lock_public_api"
down_revision: Union[str, None] = "0012_scheduler_lease"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

LOCK_SQL = """
DO $$
DECLARE
    item record;
    api_role text;
BEGIN
    FOR item IN
        SELECT c.relname FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p')
          AND pg_get_userbyid(c.relowner) = current_user
    LOOP
        EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY', item.relname);
    END LOOP;

    FOREACH api_role IN ARRAY ARRAY['anon', 'authenticated'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = api_role) THEN
            EXECUTE format('REVOKE ALL ON ALL TABLES IN SCHEMA public FROM %I', api_role);
            EXECUTE format('REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM %I', api_role);
            EXECUTE format(
                'ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON TABLES FROM %I', api_role);
            EXECUTE format(
                'ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON SEQUENCES FROM %I', api_role);
        END IF;
    END LOOP;
END
$$;
"""


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(LOCK_SQL)


def downgrade() -> None:
    # Deliberately does nothing: rolling back code must not reopen user data.
    pass
