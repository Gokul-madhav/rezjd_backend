"""Database engine/session management for Supabase PostgreSQL.

Design notes
------------
* The engine is created lazily.  Importing the application never opens a
  connection, so the Phase 0 application (and its test-suite) keeps working
  when ``DATABASE_URL`` is unset.
* Supabase connection strings use ``postgres://`` or ``postgresql://``; SQLAlchemy
  needs the Psycopg 3 dialect name ``postgresql+psycopg://``.
* Transaction-pooler connections (Supavisor port 6543) do not support
  server-side prepared statements, so ``prepare_threshold`` is disabled there.
* Logs never contain the connection string or its password.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.engine.url import URL as SAURL
from sqlalchemy.exc import InvalidatePoolError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app import config

logger = logging.getLogger(__name__)


class DatabaseUnavailable(RuntimeError):
    """Raised when the configured career-data database cannot be used."""


_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker[Session]] = None
_test_engine: Optional[Engine] = None
_test_session_factory: Optional[sessionmaker[Session]] = None


def normalize_database_url(raw: str) -> str:
    """Normalize common PostgreSQL URL spellings for Psycopg 3.

    Accepts the exact strings copied from Supabase::

        postgres://...
        postgresql://...
        postgresql://...?sslmode=require
        postgresql://...pooler.supabase.com:6543/postgres

    The returned string still contains the password, so it must never be
    logged.  Call :func:`redacted_database_url` if a label is needed.
    """
    value = (raw or "").strip()
    if not value:
        return ""
    if value.startswith("postgres://"):
        value = "postgresql+psycopg://" + value[len("postgres://") :]
    elif value.startswith("postgresql+psycopg2://"):
        value = "postgresql+psycopg://" + value[len("postgresql+psycopg2://") :]
    elif value.startswith("postgresql://"):
        value = "postgresql+psycopg://" + value[len("postgresql://") :]

    # Supabase requires TLS.  Append it only when the URL does not already
    # specify an sslmode, and only for hosted Supabase hosts, so local
    # development databases are unaffected.
    try:
        parsed = make_url(value)
    except Exception:  # let create_engine produce the useful error later
        return value
    if (
        parsed.drivername.startswith("postgresql")
        and parsed.host
        and "supabase" in parsed.host.lower()
        and "sslmode" not in {key.lower() for key in parsed.query}
    ):
        parsed = _add_query(parsed, "sslmode", "require")
        return parsed.render_as_string(hide_password=False)
    return value


def _add_query(url: SAURL, key: str, value: str) -> SAURL:
    query = dict(url.query)
    query[key] = value
    return url.set(query=query)


def redacted_database_url(raw: str) -> str:
    """Return a log-safe label (host/database only, never credentials)."""
    value = normalize_database_url(raw)
    if not value:
        return "not configured"
    try:
        url = make_url(value)
        host = url.host or "local"
        database = url.database or "?"
        return f"{url.drivername}://{host}/{database}"
    except Exception:
        return "configured"


def _is_sqlite(url: str) -> bool:
    return url.startswith("sqlite")


def _is_supabase_pooler(url: str) -> bool:
    try:
        parsed = make_url(url)
    except Exception:
        return False
    query = {key.lower(): value for key, value in parsed.query.items()}
    host = (parsed.host or "").lower()
    return (
        "pooler.supabase.com" in host
        or str(parsed.port or "") == "6543"
        or query.get("pgbouncer", "").lower() in {"1", "true"}
    )


def _build_engine(raw_url: str) -> Engine:
    url = normalize_database_url(raw_url)
    if not url:
        raise DatabaseUnavailable("The career data store is not configured.")
    if not (url.startswith("postgresql+psycopg://") or _is_sqlite(url)):
        raise DatabaseUnavailable(
            "DATABASE_URL must use the postgresql+psycopg:// driver."
        )

    if _is_sqlite(url):
        connect_args = {}
        if ":memory:" in url:
            connect_args["check_same_thread"] = False
        return create_engine(
            url,
            echo=config.DATABASE_ECHO,
            hide_parameters=True,
            poolclass=StaticPool if ":memory:" in url else None,
            connect_args=connect_args,
        )

    connect_args: dict[str, object] = {
        "connect_timeout": config.DATABASE_CONNECT_TIMEOUT_SECONDS,
        "application_name": "rezjd-api",
        "options": f"-c statement_timeout={config.DATABASE_STATEMENT_TIMEOUT_MS}",
    }
    if _is_supabase_pooler(url):
        # PgBouncer/Supavisor transaction pooling cannot keep prepared
        # statements scoped to a client session.
        connect_args["prepare_threshold"] = None

    engine = create_engine(
        url,
        echo=config.DATABASE_ECHO,
        # Failed statements are logged without the values (names, resumes).
        hide_parameters=True,
        pool_size=config.DATABASE_POOL_SIZE,
        max_overflow=config.DATABASE_MAX_OVERFLOW,
        pool_timeout=config.DATABASE_POOL_TIMEOUT_SECONDS,
        pool_recycle=config.DATABASE_POOL_RECYCLE_SECONDS,
        connect_args=connect_args,
    )
    _ping_idle_connections(engine)
    return engine


# A connection used this recently is trusted without asking the server first.
_PING_AFTER_IDLE_SECONDS = 30


def _ping_idle_connections(engine: Engine) -> None:
    """``pool_pre_ping``, but only for connections that have been idle.

    The normal pre-ping costs one round trip on every request, which is most
    noticeable when the server and the database are far apart.
    """

    @event.listens_for(engine, "connect")
    @event.listens_for(engine, "checkin")
    def _used(dbapi_connection, record):
        record.info["last_used"] = time.monotonic()

    @event.listens_for(engine, "checkout")
    def _check(dbapi_connection, record, proxy):
        if time.monotonic() - record.info.get("last_used", 0.0) < _PING_AFTER_IDLE_SECONDS:
            return
        try:
            engine.dialect.do_ping(dbapi_connection)
        except engine.dialect.dbapi.Error as exc:
            # The pool replaces this connection, and all others opened before now.
            raise InvalidatePoolError() from exc


def configure_test_engine(engine: Engine) -> None:
    """Bind a pre-built engine (SQLite in tests) to the dependency layer.

    This is intentionally only used by tests.  Production code always derives
    its engine from ``DATABASE_URL``.
    """
    global _test_engine, _test_session_factory
    _test_engine = engine
    _test_session_factory = sessionmaker(
        bind=engine, autoflush=False, expire_on_commit=False
    )


def reset_test_engine() -> None:
    global _test_engine, _test_session_factory
    _test_engine = None
    _test_session_factory = None


def get_engine() -> Engine:
    global _engine
    if _test_engine is not None:
        return _test_engine
    if _engine is None:
        if not config.DATABASE_URL:
            raise DatabaseUnavailable("The career data store is not configured.")
        _engine = _build_engine(config.DATABASE_URL)
        logger.info("Career data store configured at %s", redacted_database_url(config.DATABASE_URL))
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _test_session_factory is not None:
        return _test_session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(), autoflush=False, expire_on_commit=False
        )
    return _session_factory


@contextmanager
def session_scope() -> Iterator[Session]:
    """Context manager for scripts and background work."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database() -> dict[str, object]:
    """Return a secret-free connectivity report for the health endpoint."""
    configured = bool(config.DATABASE_URL) or _test_engine is not None
    if not configured:
        return {"status": "not_configured", "configured": False}
    try:
        engine = get_engine()
        with engine.connect() as connection:
            # Bound the probe independently of the general statement timeout.
            if engine.dialect.name == "postgresql":
                timeout_ms = int(config.DATABASE_HEALTHCHECK_TIMEOUT_SECONDS * 1000)
                connection.execute(
                    text(f"SET LOCAL statement_timeout = {timeout_ms}")
                )
            connection.execute(text("SELECT 1"))
        return {"status": "ok", "configured": True}
    except DatabaseUnavailable:
        return {"status": "not_configured", "configured": False}
    except Exception as exc:
        # Class name only: exception text can contain host/user details.
        logger.warning("Database health check failed (%s)", type(exc).__name__)
        return {"status": "unavailable", "configured": True}


def dispose_engine() -> None:
    """Close pooled connections (used on shutdown and in tests)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
        _engine = None
        _session_factory = None
