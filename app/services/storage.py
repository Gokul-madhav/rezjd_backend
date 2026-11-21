"""Cloudflare R2 (S3-compatible) object storage for large job-description HTML.

Keeping full HTML out of Postgres controls storage cost at ingestion scale;
``Job.description_text`` (used for matching/search) always stays in Postgres
regardless of whether R2 is configured. If R2 is not configured, or a
request to it fails, every function here returns ``None`` rather than
raising - callers fall back to storing/reading HTML directly in Postgres
(see ``app.services.jobs.ingestion_service``).
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional
from uuid import UUID

from app import config

logger = logging.getLogger(__name__)

_DESCRIPTION_PREFIX = "job-descriptions"


@lru_cache(maxsize=1)
def _client():
    if not config.R2_ENABLED:
        return None
    import boto3  # imported lazily: optional dependency until R2 is configured
    from botocore.config import Config as BotoConfig

    endpoint = config.R2_ENDPOINT_URL or f"https://{config.R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=config.R2_ACCESS_KEY_ID,
        aws_secret_access_key=config.R2_SECRET_ACCESS_KEY,
        region_name="auto",
        config=BotoConfig(
            connect_timeout=config.R2_UPLOAD_TIMEOUT_SECONDS,
            read_timeout=config.R2_UPLOAD_TIMEOUT_SECONDS,
            retries={"max_attempts": 2},
            # R2 only supports path-style requests (endpoint/bucket/key); boto3's
            # default virtual-hosted-style (bucket.endpoint) does not resolve.
            s3={"addressing_style": "path"},
        ),
    )


def _description_key(job_id: UUID) -> str:
    return f"{_DESCRIPTION_PREFIX}/{job_id}.html"


def put_job_description_html(job_id: UUID, html: str) -> Optional[str]:
    """Upload HTML to R2 and return its object key, or None if unavailable/failed."""
    if not html:
        return None
    client = _client()
    if client is None:
        return None
    key = _description_key(job_id)
    try:
        client.put_object(
            Bucket=config.R2_BUCKET,
            Key=key,
            Body=html.encode("utf-8"),
            ContentType="text/html; charset=utf-8",
        )
        return key
    except Exception:
        logger.warning(
            "R2 upload failed for job %s; falling back to inline storage", job_id, exc_info=True
        )
        return None


def get_job_description_html(key: Optional[str]) -> Optional[str]:
    """Fetch previously stored HTML, or None if unavailable/missing/failed."""
    if not key:
        return None
    client = _client()
    if client is None:
        return None
    try:
        obj = client.get_object(Bucket=config.R2_BUCKET, Key=key)
        return obj["Body"].read().decode("utf-8")
    except Exception:
        logger.warning("R2 fetch failed for key %s", key, exc_info=True)
        return None


def delete_job_description_html(key: Optional[str]) -> None:
    """Best-effort delete; never raises (e.g. called during job purge)."""
    if not key:
        return
    client = _client()
    if client is None:
        return
    try:
        client.delete_object(Bucket=config.R2_BUCKET, Key=key)
    except Exception:
        logger.warning("R2 delete failed for key %s", key, exc_info=True)


def delete_job_description_html_many(keys) -> None:
    """Best-effort bulk delete (up to 1000 keys per R2 request); never raises."""
    keys = [k for k in keys if k]
    if not keys:
        return
    client = _client()
    if client is None:
        return
    for start in range(0, len(keys), 1000):
        chunk = keys[start:start + 1000]
        try:
            client.delete_objects(
                Bucket=config.R2_BUCKET,
                Delete={"Objects": [{"Key": k} for k in chunk], "Quiet": True},
            )
        except Exception:
            logger.warning("R2 bulk delete failed for %d key(s)", len(chunk), exc_info=True)
