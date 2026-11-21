"""Job ingestion CLI (manual runs and cron/scheduler entry point).

Examples (from rezjd_backend/):

    # list configured sources
    .venv\\Scripts\\python.exe -m app.scripts.ingest_jobs list

    # register a source (validated against the connector)
    .venv\\Scripts\\python.exe -m app.scripts.ingest_jobs add greenhouse "GitLab" board_token=gitlab company_name=GitLab
    .venv\\Scripts\\python.exe -m app.scripts.ingest_jobs add lever "Palantir" site=palantir company_name=Palantir

    # ingest all enabled sources (what a scheduler should run)
    .venv\\Scripts\\python.exe -m app.scripts.ingest_jobs run

    # ingest one source by name or id
    .venv\\Scripts\\python.exe -m app.scripts.ingest_jobs run --source GitLab

    # enable / disable a problematic source
    .venv\\Scripts\\python.exe -m app.scripts.ingest_jobs disable GitLab

    # retention cleanup (expired jobs nobody saved, old run logs)
    .venv\\Scripts\\python.exe -m app.scripts.ingest_jobs purge

Exit code is non-zero if any source failed, so schedulers can alert on it.
"""
from __future__ import annotations

import argparse
import logging
import sys
import uuid

from sqlalchemy import or_, select

from app.db.job_models import JobSource
from app.db.session import session_scope
from app.logging_config import configure_logging
from app.services.jobs.base_connector import ConnectorConfigError
from app.services.jobs.ingestion_service import (
    IngestionInProgress,
    create_source,
    enabled_sources,
    purge_old_records,
    run_ingestion,
    source_is_runnable,
)

logger = logging.getLogger("ingest_jobs")


def _find(db, ref: str) -> JobSource:
    try:
        cond = or_(JobSource.id == uuid.UUID(ref), JobSource.name == ref)
    except ValueError:
        cond = JobSource.name == ref
    source = db.scalar(select(JobSource).where(cond))
    if source is None:
        raise SystemExit(f"Source not found: {ref}")
    return source


def cmd_list(_args) -> int:
    with session_scope() as db:
        rows = list(db.scalars(select(JobSource).order_by(JobSource.name)))
        if not rows:
            print("No job sources configured.")
        for s in rows:
            print(f"{s.id}  {'on ' if s.is_enabled else 'off'}  {s.provider:<10} {s.name:<30} "
                  f"last_ok={s.last_successful_at}  error={s.last_error_summary or '-'}")
    return 0


def cmd_add(args) -> int:
    cfg = {}
    for pair in args.config:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"Config must be key=value, got: {pair}")
        cfg[key.strip()] = int(value) if key.strip() == "stale_days" else value.strip()
    with session_scope() as db:
        try:
            source = create_source(db, name=args.name, provider=args.provider, configuration=cfg)
        except ConnectorConfigError as exc:
            raise SystemExit(f"Invalid configuration: {exc}")
        print(f"Created source {source.id} ({source.provider}: {source.name}) -> {source.base_url}")
    return 0


def cmd_toggle(args, enabled: bool) -> int:
    with session_scope() as db:
        source = _find(db, args.source)
        source.is_enabled = enabled
        print(f"{source.name}: {'enabled' if enabled else 'disabled'}")
    return 0


def cmd_run(args) -> int:
    failures = 0
    with session_scope() as db:
        sources = [_find(db, args.source)] if args.source else enabled_sources(db)
        if not sources:
            print("No enabled job sources. Add one with the 'add' command.")
            return 0
        for source in sources:
            print(f"-> {source.provider}:{source.name} ...", flush=True)
            # Circuit breaker: a source that is blocked or cooling down is
            # left alone, and never counts as a failure of this invocation.
            runnable, reason = source_is_runnable(source)
            if not runnable or source.source_status == "blocked":
                print(f"   skipped: {reason or 'blocked - reset its health in Admin > Source health'}")
                continue
            try:
                run = run_ingestion(db, source, trigger=args.trigger)
            except IngestionInProgress as exc:
                print(f"   skipped: {exc}")
                continue
            print(f"   {run.status}: fetched={run.records_fetched} created={run.records_created} "
                  f"updated={run.records_updated} unchanged={run.records_unchanged} "
                  f"skipped={run.records_skipped} expired={run.records_expired} errors={run.error_count}")
            if run.error_summary:
                print(f"   errors: {run.error_summary[:500]}")
            if run.status == "failed":
                failures += 1
    return 1 if failures else 0


def cmd_purge(_args) -> int:
    with session_scope() as db:
        print(purge_old_records(db))
    return 0


def main(argv=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(prog="ingest_jobs", description="RezJd job ingestion")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    add = sub.add_parser("add")
    add.add_argument("provider")
    add.add_argument("name")
    add.add_argument("config", nargs="*", help="key=value connector settings")
    for name in ("enable", "disable"):
        p = sub.add_parser(name)
        p.add_argument("source")
    run = sub.add_parser("run")
    run.add_argument("--source", help="source name or id (default: all enabled)")
    run.add_argument("--trigger", default="cli", choices=["cli", "schedule"])
    sub.add_parser("purge")
    args = parser.parse_args(argv)
    if args.command == "list":
        return cmd_list(args)
    if args.command == "add":
        return cmd_add(args)
    if args.command == "enable":
        return cmd_toggle(args, True)
    if args.command == "disable":
        return cmd_toggle(args, False)
    if args.command == "run":
        return cmd_run(args)
    return cmd_purge(args)


if __name__ == "__main__":
    sys.exit(main())
