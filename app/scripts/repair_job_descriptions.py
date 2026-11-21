"""One-off repair of job descriptions stored in R2.

    python -m app.scripts.repair_job_descriptions            # dry run: counts only
    python -m app.scripts.repair_job_descriptions --apply    # make the changes

What it does (all three steps run together):

1. Missing R2 objects - a job points at an R2 key that does not exist: its
   description is rebuilt from the stored plain text into Postgres and the
   dead key is cleared.
2. Postgres copy - a job whose HTML lives only in R2 gets a Postgres copy
   (downloaded from R2), so it can never go blank again.
3. Orphans - R2 objects that no job points at (left by interrupted runs) are
   deleted. Objects written in the last hour are skipped, since a run that is
   still in progress may not have committed its rows yet.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update

from app import config
from app.db.job_models import Job
from app.db.session import session_scope
from app.services import storage
from app.services.jobs.normalization import text_to_html

PREFIX = "job-descriptions/"
CHUNK = 500


def _list_objects(client) -> dict[str, datetime]:
    objects: dict[str, datetime] = {}
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=config.R2_BUCKET, Prefix=PREFIX):
        for obj in page.get("Contents", []):
            objects[obj["Key"]] = obj["LastModified"]
    return objects


def _download(key: str) -> tuple[str, str | None]:
    return key, storage.get_job_description_html(key)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="write the changes (default: dry run)")
    parser.add_argument("--workers", type=int, default=16, help="parallel R2 downloads (default 16)")
    args = parser.parse_args(argv)

    client = storage._client()
    if client is None:
        print("R2 is not configured on this machine; nothing to repair.")
        return 1

    print(f"Bucket: {config.R2_BUCKET}  ({'APPLY' if args.apply else 'dry run'})")
    objects = _list_objects(client)
    print(f"R2 objects under {PREFIX}: {len(objects)}")

    with session_scope() as db:
        rows = db.execute(
            select(Job.id, Job.description_html_r2_key, Job.description, Job.description_text)
            .where(Job.description_html_r2_key.is_not(None))
        ).all()
        referenced = {r.description_html_r2_key for r in rows}
        missing = [r for r in rows if r.description_html_r2_key not in objects]
        r2_only = [r for r in rows if r.description_html_r2_key in objects and not r.description]
        cutoff = datetime.now(timezone.utc) - timedelta(hours=1)
        orphans = [k for k, modified in objects.items() if k not in referenced and modified < cutoff]
        rebuildable = sum(1 for r in missing if r.description or r.description_text)

        print(f"Jobs pointing at R2:                 {len(rows)}")
        print(f"  1. R2 object missing:             {len(missing)}  ({rebuildable} rebuildable from text, "
              f"{len(missing) - rebuildable} have no text at all)")
        print(f"  2. HTML only in R2 (needs copy):  {len(r2_only)}")
        print(f"  3. Orphan R2 objects to delete:   {len(orphans)}")
        if not args.apply:
            print("\nDry run - nothing changed. Re-run with --apply to make these changes.")
            return 0

        # 1. Rebuild missing descriptions from the plain text and clear dead keys.
        done = 0
        for i in range(0, len(missing), CHUNK):
            db.execute(update(Job), [
                {"id": r.id, "description": r.description or text_to_html(r.description_text),
                 "description_html_r2_key": None}
                for r in missing[i:i + CHUNK]
            ])
            db.commit()
            done += len(missing[i:i + CHUNK])
            print(f"  rebuilt {done}/{len(missing)}", end="\r")
        print(f"  1. rebuilt {done} description(s) from text            ")

        # 2. Copy R2-only HTML into Postgres.
        copied = failed = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            by_key = {r.description_html_r2_key: r.id for r in r2_only}
            batch: list[tuple] = []
            for key, html in pool.map(_download, list(by_key)):
                if html:
                    batch.append((by_key[key], html))
                else:
                    failed += 1
                if len(batch) >= CHUNK:
                    db.execute(update(Job), [{"id": j, "description": v} for j, v in batch])
                    db.commit()
                    copied += len(batch)
                    batch.clear()
                    print(f"  copied {copied}/{len(r2_only)}", end="\r")
            if batch:
                db.execute(update(Job), [{"id": j, "description": v} for j, v in batch])
            db.commit()
            copied += len(batch)
        print(f"  2. copied {copied} description(s) into Postgres ({failed} could not be downloaded)")

    # 3. Delete orphans (after the DB work, so nothing referenced is touched).
    storage.delete_job_description_html_many(orphans)
    print(f"  3. deleted {len(orphans)} orphan object(s)")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
