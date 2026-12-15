"""Alembic environment for RezJd.

The URL is read from ``-x db_url``, then ``sqlalchemy.url`` in the ini file,
then ``DATABASE_URL``.  It is normalized for Psycopg 3 and never logged.
"""
from __future__ import annotations

import logging
import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine, pool

# Make the backend package importable when running `alembic` from this folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.environment import load_environment  # noqa: E402

load_environment()

from app.db import models  # noqa: E402,F401  (register all tables)
from app.db.base import Base  # noqa: E402
from app.db.session import normalize_database_url  # noqa: E402

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

logger = logging.getLogger("alembic.env")
target_metadata = Base.metadata


def _database_url() -> str:
    xargs = context.get_x_argument(as_dictionary=True)
    candidates = [
        xargs.get("db_url"),
        config.get_main_option("sqlalchemy.url"),
        os.getenv("DATABASE_URL"),
    ]
    for candidate in candidates:
        if candidate and candidate.strip():
            return normalize_database_url(candidate)
    raise RuntimeError(
        "DATABASE_URL is not set. Configure the Supabase PostgreSQL connection "
        "string before running Alembic. See docs/PHASE1_SUPABASE_SETUP.md."
    )


def run_migrations_offline() -> None:
    url = _database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    url = _database_url()
    connectable = create_engine(url, poolclass=pool.NullPool)
    is_sqlite = url.startswith("sqlite")
    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
                render_as_batch=is_sqlite,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
