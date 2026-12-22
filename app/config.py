"""Central configuration.

All values are read from the environment once at import time.  Secrets are
never logged.  Validation is intentionally non-fatal at import time so the
API can still boot to serve the health check and LaTeX compilation; protected
operations fail closed when their required configuration is missing.
"""
from __future__ import annotations

import logging
import os
from typing import Iterable

from app.environment import load_environment

load_environment()

logger = logging.getLogger(__name__)


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int, *, minimum: int = 0, maximum: int | None = None) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid integer for %s; using default %s", name, default)
        return default
    if value < minimum:
        logger.warning("%s below minimum %s; using %s", name, minimum, minimum)
        return minimum
    if maximum is not None and value > maximum:
        logger.warning("%s above maximum %s; using %s", name, maximum, maximum)
        return maximum
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: Iterable[str] = ()) -> tuple[str, ...]:
    raw = os.getenv(name)
    # A key present but blank means "not set", so documented defaults still
    # apply; otherwise an empty `ALLOWED_ORIGINS=` in .env would deny every
    # cross-origin request instead of falling back to the default origins.
    if raw is None or not raw.strip():
        return tuple(default)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


# ---------------------------------------------------------------------------
# Runtime environment
# ---------------------------------------------------------------------------
APP_ENV = _env("APP_ENV", "development").lower()
DEBUG = _env_bool("DEBUG", APP_ENV == "development")

# API docs (/docs) in production: off unless ENABLE_DOCS is true and
# DOCS_PASSWORD has at least DOCS_PASSWORD_MIN_CHARS characters.
ENABLE_DOCS = _env_bool("ENABLE_DOCS", False)
DOCS_USERNAME = _env("DOCS_USERNAME", "docs") or "docs"
DOCS_PASSWORD = _env("DOCS_PASSWORD", "")
DOCS_PASSWORD_MIN_CHARS = 12


def docs_password_ok() -> bool:
    return len(DOCS_PASSWORD) >= DOCS_PASSWORD_MIN_CHARS


# Persistence backend for billing/payment/telemetry state.
# "firebase" is the only production-safe value; "memory" is test-only.
STORE_BACKEND = _env("REZJD_STORE", "firebase").lower()

# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
OPENAI_API_KEY = _env("OPENAI_API_KEY", "")
OPENAI_TIMEOUT_SECONDS = _env_int("OPENAI_TIMEOUT_SECONDS", 60, minimum=5, maximum=300)
OPENAI_MAX_RETRIES = _env_int("OPENAI_MAX_RETRIES", 2, minimum=0, maximum=5)

# Per-agent model configuration (unchanged defaults preserve current behaviour).
MODEL_ANALYZE = _env("MODEL_ANALYZE", "gpt-4o")
MODEL_QUESTIONS = _env("MODEL_QUESTIONS", "gpt-4o")
MODEL_SUGGESTIONS = _env("MODEL_SUGGESTIONS", "gpt-4o")
MODEL_SCORES = _env("MODEL_SCORES", "gpt-4o-mini")
MODEL_LATEX = _env("MODEL_LATEX", "gpt-4o")
MODEL_LATEX_REPAIR = _env("MODEL_LATEX_REPAIR", "gpt-4o")
MODEL_ROAST = _env("MODEL_ROAST", "gpt-4o")

# ---------------------------------------------------------------------------
# Razorpay
# ---------------------------------------------------------------------------
RAZORPAY_KEY_ID = _env("RAZORPAY_KEY_ID", "")
RAZORPAY_KEY_SECRET = _env("RAZORPAY_KEY_SECRET", "")
# Set in Razorpay Dashboard -> Webhooks; not the same value as the key secret.
RAZORPAY_WEBHOOK_SECRET = _env("RAZORPAY_WEBHOOK_SECRET", "")
RAZORPAY_TIMEOUT_SECONDS = _env_int("RAZORPAY_TIMEOUT_SECONDS", 20, minimum=5, maximum=120)

# ---------------------------------------------------------------------------
# Firebase Admin (server-side identity + Realtime Database writes)
# ---------------------------------------------------------------------------
FIREBASE_PROJECT_ID = _env("FIREBASE_PROJECT_ID", "")
FIREBASE_DATABASE_URL = _env("FIREBASE_DATABASE_URL", "")
FIREBASE_SERVICE_ACCOUNT_FILE = _env("FIREBASE_SERVICE_ACCOUNT_FILE", "")
if FIREBASE_SERVICE_ACCOUNT_FILE and not os.path.isabs(FIREBASE_SERVICE_ACCOUNT_FILE):
    # A relative path is resolved against the backend folder, not the current
    # directory, so the same .env works on any machine and from any shell.
    FIREBASE_SERVICE_ACCOUNT_FILE = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), FIREBASE_SERVICE_ACCOUNT_FILE
    )
    if not os.path.isfile(FIREBASE_SERVICE_ACCOUNT_FILE) and _env("GOOGLE_APPLICATION_CREDENTIALS"):
        # environments.json names this file everywhere; a host that brings its
        # own Google credentials does not have it and must not be blocked by it.
        FIREBASE_SERVICE_ACCOUNT_FILE = ""
FIREBASE_SERVICE_ACCOUNT_JSON = _env("FIREBASE_SERVICE_ACCOUNT_JSON", "")

# Comma-separated allowlists.  Admin status is always resolved server-side;
# never trust a role stored in the Realtime Database.
ADMIN_UIDS = frozenset(_env_list("ADMIN_UIDS"))
ADMIN_EMAILS = frozenset(email.lower() for email in _env_list("ADMIN_EMAILS"))

# Maximum login session length.  A Firebase sign-in older than this is
# rejected and the user must sign in again (token refreshes do not extend it).
SESSION_MAX_AGE_SECONDS = _env_int(
    "SESSION_MAX_AGE_SECONDS", 3 * 60 * 60, minimum=300, maximum=30 * 24 * 60 * 60
)

# ---------------------------------------------------------------------------
# PostgreSQL / Supabase (Phase 1 Career Workspace)
#
# This is separate from the Firebase Realtime Database used for billing and
# legacy application state.  PostgreSQL is the source of truth only for the
# career profile, education, experience, skills, projects, resume metadata and
# resume version history.
#
# Leave DATABASE_URL empty to run the existing application without the Career
# Workspace.  Workspace endpoints then fail closed with 503; the rest of the
# API (auth, uploads, analysis, resume generation, billing, payments) keeps
# working exactly as before.
# ---------------------------------------------------------------------------
DATABASE_URL = _env("DATABASE_URL", "")
DATABASE_POOL_SIZE = _env_int("DATABASE_POOL_SIZE", 5, minimum=1, maximum=20)
DATABASE_MAX_OVERFLOW = _env_int("DATABASE_MAX_OVERFLOW", 5, minimum=0, maximum=20)
DATABASE_POOL_TIMEOUT_SECONDS = _env_int("DATABASE_POOL_TIMEOUT_SECONDS", 10, minimum=1, maximum=120)
DATABASE_POOL_RECYCLE_SECONDS = _env_int(
    "DATABASE_POOL_RECYCLE_SECONDS", 1800, minimum=60, maximum=86400
)
DATABASE_CONNECT_TIMEOUT_SECONDS = _env_int(
    "DATABASE_CONNECT_TIMEOUT_SECONDS", 10, minimum=1, maximum=120
)
DATABASE_HEALTHCHECK_TIMEOUT_SECONDS = _env_int(
    "DATABASE_HEALTHCHECK_TIMEOUT_SECONDS", 5, minimum=1, maximum=60
)
DATABASE_ECHO = _env_bool("DATABASE_ECHO", False)
# Optional server-side statement timeout for PostgreSQL (milliseconds).
DATABASE_STATEMENT_TIMEOUT_MS = _env_int(
    "DATABASE_STATEMENT_TIMEOUT_MS", 15000, minimum=1000, maximum=300000
)

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
_DEFAULT_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "https://rezjd.in",
    "https://www.rezjd.in",
    "https://app.rezjd.in",
)
ALLOWED_ORIGINS = _env_list("ALLOWED_ORIGINS", _DEFAULT_ORIGINS)

# ---------------------------------------------------------------------------
# Upload / text limits
# ---------------------------------------------------------------------------
MAX_UPLOAD_BYTES = _env_int("MAX_UPLOAD_BYTES", 5 * 1024 * 1024, minimum=1024, maximum=25 * 1024 * 1024)
MAX_PDF_PAGES = _env_int("MAX_PDF_PAGES", 20, minimum=1, maximum=100)
# DOCX is a zip container: cap the total uncompressed size so a tiny upload
# cannot expand into gigabytes ("zip bomb") during text extraction.
MAX_DOCX_UNCOMPRESSED_BYTES = _env_int(
    "MAX_DOCX_UNCOMPRESSED_BYTES", 50 * 1024 * 1024, minimum=1024 * 1024, maximum=250 * 1024 * 1024
)
MAX_TEXT_CHARS = _env_int("MAX_TEXT_CHARS", 60_000, minimum=1_000, maximum=250_000)
MAX_JSON_BODY_BYTES = _env_int("MAX_JSON_BODY_BYTES", 1_000_000, minimum=8_192, maximum=10_000_000)

# ---------------------------------------------------------------------------
# LaTeX compilation
# ---------------------------------------------------------------------------
LATEX_ENGINE = _env("LATEX_ENGINE", "pdflatex")
LATEX_MAX_RETRIES = _env_int("LATEX_MAX_RETRIES", 2, minimum=0, maximum=5)
LATEX_TIMEOUT_SECONDS = _env_int("LATEX_TIMEOUT_SECONDS", 60, minimum=5, maximum=300)
LATEX_MAX_SOURCE_CHARS = _env_int("LATEX_MAX_SOURCE_CHARS", 200_000, minimum=1_000, maximum=1_000_000)
LATEX_MAX_PDF_BYTES = _env_int("LATEX_MAX_PDF_BYTES", 15 * 1024 * 1024, minimum=1024, maximum=50 * 1024 * 1024)
LATEX_ALLOW_REMOTE_FALLBACK = _env_bool("LATEX_ALLOW_REMOTE_FALLBACK", True)
TEXLIVE_TIMEOUT_SECONDS = _env_int("TEXLIVE_TIMEOUT_SECONDS", 60, minimum=10, maximum=180)

# ---------------------------------------------------------------------------
# Billing / operations
# ---------------------------------------------------------------------------
FREE_CREDIT_AMOUNT = _env_int("FREE_CREDIT_AMOUNT", 1, minimum=0, maximum=10)
OPERATION_LEASE_SECONDS = _env_int("OPERATION_LEASE_SECONDS", 900, minimum=60, maximum=7200)
MAX_OPERATIONS_PER_USER = _env_int("MAX_OPERATIONS_PER_USER", 100, minimum=10, maximum=1000)

# The steps after a paid analysis are included in its price, up to these
# limits.  They are far above normal use and exist to stop abuse.
AI_STEP_LIMITS = {
    "questions": _env_int("AI_QUESTIONS_PER_ANALYSIS", 10, minimum=1),
    "suggestions": _env_int("AI_SUGGESTIONS_PER_ANALYSIS", 10, minimum=1),
    "rewrite": _env_int("AI_REWRITES_PER_ANALYSIS", 50, minimum=1),
    "generate": _env_int("AI_GENERATIONS_PER_ANALYSIS", 20, minimum=1),
}
# Per user per day (UTC), across all analyses.
AI_DAILY_STEPS_PER_USER = _env_int("AI_DAILY_STEPS_PER_USER", 300, minimum=1)
AI_DAILY_REPAIRS_PER_USER = _env_int("AI_DAILY_REPAIRS_PER_USER", 20, minimum=0)
# Resume Roast is public: limit each visitor and the whole site per day (UTC).
ROAST_DAILY_PER_VISITOR = _env_int("ROAST_DAILY_PER_VISITOR", 20, minimum=1)
ROAST_DAILY_TOTAL = _env_int("ROAST_DAILY_TOTAL", 500, minimum=0)
# Buddy, the signed-in assistant: free for users, so its cost is bounded per
# user and for the whole site per day (UTC). 0 switches it off.
ASSISTANT_DAILY_PER_USER = _env_int("ASSISTANT_DAILY_PER_USER", 60, minimum=0)
ASSISTANT_DAILY_TOTAL = _env_int("ASSISTANT_DAILY_TOTAL", 3000, minimum=0)

# ---------------------------------------------------------------------------
# Rate limiting (in-process; see docs for multi-instance limitations)
# ---------------------------------------------------------------------------
RATE_LIMIT_ENABLED = _env_bool("RATE_LIMIT_ENABLED", True)
RATE_LIMIT_UPLOAD_PER_MINUTE = _env_int("RATE_LIMIT_UPLOAD_PER_MINUTE", 20, minimum=1)
RATE_LIMIT_GPT_PER_MINUTE = _env_int("RATE_LIMIT_GPT_PER_MINUTE", 20, minimum=1)
RATE_LIMIT_COMPILE_PER_MINUTE = _env_int("RATE_LIMIT_COMPILE_PER_MINUTE", 10, minimum=1)
RATE_LIMIT_PAYMENT_PER_MINUTE = _env_int("RATE_LIMIT_PAYMENT_PER_MINUTE", 10, minimum=1)
RATE_LIMIT_TELEMETRY_PER_MINUTE = _env_int("RATE_LIMIT_TELEMETRY_PER_MINUTE", 120, minimum=1)
RATE_LIMIT_WAITLIST_PER_MINUTE = _env_int("RATE_LIMIT_WAITLIST_PER_MINUTE", 10, minimum=1)

# Founding plans can be bought by anyone while this is true (pre-launch).
# Set to false at launch: after that only existing founding members can renew,
# for FOUNDING_RENEWAL_DAYS after their first founding purchase.
FOUNDING_SALES_OPEN = _env_bool("FOUNDING_SALES_OPEN", True)
FOUNDING_RENEWAL_DAYS = _env_int("FOUNDING_RENEWAL_DAYS", 365, minimum=1, maximum=3650)
# Founding prices are limited to the first N buyers (existing members can still renew/upgrade).
FOUNDING_SPOTS = _env_int("FOUNDING_SPOTS", 300, minimum=1, maximum=1_000_000)
RATE_LIMIT_JOBS_PER_MINUTE = _env_int("RATE_LIMIT_JOBS_PER_MINUTE", 120, minimum=1)
RATE_LIMIT_ROAST_PER_MINUTE = _env_int("RATE_LIMIT_ROAST_PER_MINUTE", 6, minimum=1)
RATE_LIMIT_ASSISTANT_PER_MINUTE = _env_int("RATE_LIMIT_ASSISTANT_PER_MINUTE", 10, minimum=1)


def _env_float(name: str, default: float, *, minimum: float = 0.0, maximum: float = 1.0) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default
    return max(minimum, min(maximum, value))


# ---------------------------------------------------------------------------
# Phase 2 — Job Intelligence Engine
# ---------------------------------------------------------------------------
# The admin-triggered API ingestion endpoint is disabled unless this is true.
# The CLI (`python -m app.scripts.ingest_jobs`) works regardless.
JOB_INGESTION_ENABLED = _env_bool("JOB_INGESTION_ENABLED", False)
JOB_INGESTION_BATCH_SIZE = _env_int("JOB_INGESTION_BATCH_SIZE", 100, minimum=10, maximum=1000)
JOB_INGESTION_MAX_JOBS_PER_SOURCE = _env_int(
    "JOB_INGESTION_MAX_JOBS_PER_SOURCE", 2000, minimum=10, maximum=20000
)
JOB_INGESTION_TIMEOUT_SECONDS = _env_int("JOB_INGESTION_TIMEOUT_SECONDS", 20, minimum=3, maximum=120)
JOB_INGESTION_MAX_RETRIES = _env_int("JOB_INGESTION_MAX_RETRIES", 3, minimum=0, maximum=6)
# A source whose scrape fails this many times in a row is stopped (marked
# "blocked") and the admins are notified; it stays stopped until an admin
# resets it. Within one run, the aggregator also gives up after this many
# job descriptions in a row could not be fetched.
JOB_SOURCE_FAILURE_LIMIT = _env_int("JOB_SOURCE_FAILURE_LIMIT", 3, minimum=1, maximum=20)
JOB_INGESTION_USER_AGENT = _env(
    "JOB_INGESTION_USER_AGENT", "RezJdJobBot/1.0 (+https://rezjd.in)"
)
# Days a job may go unseen (while its source keeps ingesting successfully)
# before it is marked expired. Per-source `stale_days` overrides this.
JOB_STALE_DAYS_DEFAULT = _env_int("JOB_STALE_DAYS_DEFAULT", 30, minimum=1, maximum=365)
JOB_STALE_DAYS_GREENHOUSE = _env_int("JOB_STALE_DAYS_GREENHOUSE", 3, minimum=1, maximum=365)
JOB_STALE_DAYS_LEVER = _env_int("JOB_STALE_DAYS_LEVER", 3, minimum=1, maximum=365)
JOB_STALE_DAYS_CAREER_SITE = _env_int("JOB_STALE_DAYS_CAREER_SITE", 7, minimum=1, maximum=365)
JOB_STALE_DAYS_HIRINGCAFE = _env_int("JOB_STALE_DAYS_HIRINGCAFE", 3, minimum=1, maximum=365)

# HiringCafe connector: public listing pages, no auth, but behind Cloudflare -
# requires curl_cffi browser-TLS impersonation (see hiringcafe_connector.py).
# A source's own `configuration` can override max_pages/fetch_details per run.
HIRINGCAFE_IMPERSONATE = _env("HIRINGCAFE_IMPERSONATE", "chrome")
HIRINGCAFE_REQUEST_DELAY_SECONDS = _env_float(
    "HIRINGCAFE_REQUEST_DELAY_SECONDS", 1.5, minimum=0.0, maximum=10.0
)
HIRINGCAFE_TIMEOUT_SECONDS = _env_int("HIRINGCAFE_TIMEOUT_SECONDS", 40, minimum=5, maximum=120)
HIRINGCAFE_MAX_RETRIES = _env_int("HIRINGCAFE_MAX_RETRIES", 5, minimum=1, maximum=10)
HIRINGCAFE_DEFAULT_MAX_PAGES = _env_int("HIRINGCAFE_DEFAULT_MAX_PAGES", 10, minimum=1, maximum=100)

# Scraper engine (python -m app.scraper_engine). Whether scheduled scrapes run
# is controlled by the scheduler_settings row, editable from the admin panel.
# True: the API starts the engine as a child process (app/engine_process.py).
RUN_SCRAPER_ENGINE = _env_bool("RUN_SCRAPER_ENGINE", False)
# Minimum seconds between two requests to the same host (per process).
JOB_INGESTION_MIN_INTERVAL_SECONDS = _env_float(
    "JOB_INGESTION_MIN_INTERVAL_SECONDS", 0.5, minimum=0.0, maximum=30.0
)
JOB_SCHEDULER_TICK_SECONDS = _env_int("JOB_SCHEDULER_TICK_SECONDS", 60, minimum=15, maximum=3600)
# Company career-site collection (robots.txt-compliant, same-site only).
CAREER_CRAWL_MAX_PAGES = _env_int("CAREER_CRAWL_MAX_PAGES", 25, minimum=1, maximum=50)
CAREER_CRAWL_DELAY_SECONDS = _env_float("CAREER_CRAWL_DELAY_SECONDS", 1.0, minimum=0.0, maximum=10.0)
# Headless Chromium fallback for JavaScript-rendered career pages (Playwright).
CAREER_BROWSER_RENDERING = _env_bool("CAREER_BROWSER_RENDERING", True)
CAREER_BROWSER_TIMEOUT_SECONDS = _env_int("CAREER_BROWSER_TIMEOUT_SECONDS", 30, minimum=5, maximum=120)
CAREER_BROWSER_MAX_PAGES = _env_int("CAREER_BROWSER_MAX_PAGES", 10, minimum=1, maximum=30)
# Expired/removed jobs older than this are deleted unless a user saved them.
JOB_RETENTION_DAYS = _env_int("JOB_RETENTION_DAYS", 180, minimum=7, maximum=3650)
# How often the old-job cleanup checks whether to run. Whether it deletes
# anything (and the age threshold) is set by an admin in the panel.
JOB_MAX_AGE_SWEEP_MINUTES = _env_int("JOB_MAX_AGE_SWEEP_MINUTES", 60, minimum=5, maximum=1440)
INGESTION_RUN_RETENTION_DAYS = _env_int("INGESTION_RUN_RETENTION_DAYS", 90, minimum=7, maximum=3650)
# A still-active job's last_seen_at is only re-touched if it is older than
# this, instead of on every ingestion run - every run otherwise rewrites
# every active row's tuple (Postgres MVCC bloat) for no information gain.
JOB_LAST_SEEN_TOUCH_THROTTLE_HOURS = _env_int(
    "JOB_LAST_SEEN_TOUCH_THROTTLE_HOURS", 6, minimum=1, maximum=168
)

# --- Object storage (Cloudflare R2) for job description HTML --------------
# Large description HTML is kept out of Postgres to control storage cost at
# ingestion scale; description_text (used for matching/search) always stays
# in Postgres regardless. Leave these unset to disable R2 and fall back to
# storing HTML directly in Postgres (see app.services.storage).
R2_ACCOUNT_ID = _env("R2_ACCOUNT_ID")
R2_ACCESS_KEY_ID = _env("R2_ACCESS_KEY_ID")
R2_SECRET_ACCESS_KEY = _env("R2_SECRET_ACCESS_KEY")
R2_BUCKET = _env("R2_BUCKET")
# Optional override; derived from R2_ACCOUNT_ID otherwise.
R2_ENDPOINT_URL = _env("R2_ENDPOINT_URL")
R2_UPLOAD_TIMEOUT_SECONDS = _env_int("R2_UPLOAD_TIMEOUT_SECONDS", 10, minimum=1, maximum=60)
R2_ENABLED = bool(R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY and R2_BUCKET and (R2_ACCOUNT_ID or R2_ENDPOINT_URL))

JOB_MATCH_SKILL_WEIGHT = _env_float("JOB_MATCH_SKILL_WEIGHT", 0.40)
JOB_MATCH_ROLE_WEIGHT = _env_float("JOB_MATCH_ROLE_WEIGHT", 0.20)
JOB_MATCH_EXPERIENCE_WEIGHT = _env_float("JOB_MATCH_EXPERIENCE_WEIGHT", 0.15)
JOB_MATCH_LOCATION_WEIGHT = _env_float("JOB_MATCH_LOCATION_WEIGHT", 0.10)
JOB_MATCH_DESCRIPTION_WEIGHT = _env_float("JOB_MATCH_DESCRIPTION_WEIGHT", 0.10)
JOB_MATCH_SALARY_WEIGHT = _env_float("JOB_MATCH_SALARY_WEIGHT", 0.05)
# Recommendation ranking: final = match * W_MATCH + freshness * W_FRESH.
JOB_RECOMMEND_MATCH_WEIGHT = _env_float("JOB_RECOMMEND_MATCH_WEIGHT", 0.85)
JOB_RECOMMEND_FRESHNESS_WEIGHT = _env_float("JOB_RECOMMEND_FRESHNESS_WEIGHT", 0.15)
# How many recent active jobs are scored per recommendation request.
JOB_RECOMMEND_CANDIDATES = _env_int("JOB_RECOMMEND_CANDIDATES", 300, minimum=20, maximum=2000)
# In-app notification threshold for new strong matches.
JOB_ALERT_MIN_SCORE = _env_int("JOB_ALERT_MIN_SCORE", 75, minimum=0, maximum=100)


def _redacted_presence(value: str) -> str:
    return "configured" if value else "missing"


def validate_startup_config() -> list[str]:
    """Log a non-fatal configuration report and return problems.

    Protected endpoints fail closed when their dependencies are absent; the
    report makes the gap obvious at boot without preventing the health check
    from coming up.
    """
    problems: list[str] = []

    if STORE_BACKEND not in {"firebase", "memory"}:
        problems.append(f"REZJD_STORE must be 'firebase' or 'memory', got {STORE_BACKEND!r}")
        logger.error("Unknown REZJD_STORE value %r; billing will fail closed.", STORE_BACKEND)

    if STORE_BACKEND == "memory" and APP_ENV == "production":
        problems.append("REZJD_STORE=memory is not permitted in production")
        logger.error("Refusing in-memory billing store in production.")

    if "*" in ALLOWED_ORIGINS:
        problems.append("ALLOWED_ORIGINS must not contain '*' when credentials are enabled")
        logger.error("ALLOWED_ORIGINS contains a wildcard; refusing wildcard CORS.")

    if APP_ENV == "production" and ENABLE_DOCS and not docs_password_ok():
        problems.append("ENABLE_DOCS is on but DOCS_PASSWORD is missing or too short")
        logger.error(
            "ENABLE_DOCS needs a DOCS_PASSWORD of at least %d characters; /docs stays off.",
            DOCS_PASSWORD_MIN_CHARS,
        )

    if not OPENAI_API_KEY:
        problems.append("OPENAI_API_KEY missing (GPT endpoints will return 503)")
        logger.warning("OPENAI_API_KEY is not configured; AI endpoints will fail closed.")

    if not (RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET):
        problems.append("RAZORPAY_KEY_ID/SECRET missing (payments will return 503)")
    elif not RAZORPAY_WEBHOOK_SECRET:
        problems.append(
            "RAZORPAY_WEBHOOK_SECRET missing (buyers who close the page after paying "
            "will not receive their purchase)"
        )
        logger.warning("Razorpay credentials are not configured; payments will fail closed.")

    if not FIREBASE_DATABASE_URL:
        problems.append("FIREBASE_DATABASE_URL missing (server-side credits/admin analytics unavailable)")
        logger.warning("FIREBASE_DATABASE_URL is not configured; billing/admin endpoints will fail closed.")

    if not (FIREBASE_SERVICE_ACCOUNT_FILE or FIREBASE_SERVICE_ACCOUNT_JSON or
            os.getenv("GOOGLE_APPLICATION_CREDENTIALS")):
        problems.append(
            "No Firebase Admin credentials configured "
            "(FIREBASE_SERVICE_ACCOUNT_FILE/JSON or GOOGLE_APPLICATION_CREDENTIALS)"
        )
        logger.warning("Firebase Admin credentials are not configured; token verification will fail closed.")
    elif (FIREBASE_SERVICE_ACCOUNT_FILE and not FIREBASE_SERVICE_ACCOUNT_JSON
          and not os.path.isfile(FIREBASE_SERVICE_ACCOUNT_FILE)):
        problems.append("FIREBASE_SERVICE_ACCOUNT_FILE points to a missing file")
        logger.warning(
            "FIREBASE_SERVICE_ACCOUNT_FILE does not exist; token verification will fail closed."
        )

    if not ADMIN_UIDS and not ADMIN_EMAILS:
        logger.warning("No ADMIN_UIDS/ADMIN_EMAILS configured; admin analytics will deny everyone.")

    if not DATABASE_URL:
        problems.append("DATABASE_URL missing (Career Workspace endpoints will return 503)")
        logger.warning(
            "DATABASE_URL is not configured; Career Workspace endpoints will fail closed."
        )

    logger.info(
        "Config: env=%s openai=%s razorpay=%s firebase_db=%s firebase_creds=%s "
        "postgres=%s admins_uids=%d admin_emails=%d origins=%d",
        APP_ENV,
        _redacted_presence(OPENAI_API_KEY),
        _redacted_presence(RAZORPAY_KEY_SECRET),
        _redacted_presence(FIREBASE_DATABASE_URL),
        _redacted_presence(
            FIREBASE_SERVICE_ACCOUNT_FILE or FIREBASE_SERVICE_ACCOUNT_JSON
            or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
        ),
        _redacted_presence(DATABASE_URL),
        len(ADMIN_UIDS),
        len(ADMIN_EMAILS),
        len(ALLOWED_ORIGINS),
    )

    if APP_ENV == "production" and problems:
        logger.error("Production configuration has %d warning(s); affected endpoints fail closed.", len(problems))

    return problems
