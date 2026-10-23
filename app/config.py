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

from dotenv import load_dotenv

load_dotenv()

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
    if raw is None:
        return tuple(default)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


# ---------------------------------------------------------------------------
# Runtime environment
# ---------------------------------------------------------------------------
APP_ENV = _env("APP_ENV", "development").lower()
DEBUG = _env_bool("DEBUG", APP_ENV == "development")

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

# ---------------------------------------------------------------------------
# Razorpay
# ---------------------------------------------------------------------------
RAZORPAY_KEY_ID = _env("RAZORPAY_KEY_ID", "")
RAZORPAY_KEY_SECRET = _env("RAZORPAY_KEY_SECRET", "")
RAZORPAY_TIMEOUT_SECONDS = _env_int("RAZORPAY_TIMEOUT_SECONDS", 20, minimum=5, maximum=120)

# ---------------------------------------------------------------------------
# Firebase Admin (server-side identity + Realtime Database writes)
# ---------------------------------------------------------------------------
FIREBASE_PROJECT_ID = _env("FIREBASE_PROJECT_ID", "")
FIREBASE_DATABASE_URL = _env("FIREBASE_DATABASE_URL", "")
FIREBASE_SERVICE_ACCOUNT_FILE = _env("FIREBASE_SERVICE_ACCOUNT_FILE", "")
FIREBASE_SERVICE_ACCOUNT_JSON = _env("FIREBASE_SERVICE_ACCOUNT_JSON", "")

# Comma-separated allowlists.  Admin status is always resolved server-side;
# never trust a role stored in the Realtime Database.
ADMIN_UIDS = frozenset(_env_list("ADMIN_UIDS"))
ADMIN_EMAILS = frozenset(email.lower() for email in _env_list("ADMIN_EMAILS"))

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
_DEFAULT_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "https://rezjd.in",
    "https://www.rezjd.in",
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

# ---------------------------------------------------------------------------
# Rate limiting (in-process; see docs for multi-instance limitations)
# ---------------------------------------------------------------------------
RATE_LIMIT_ENABLED = _env_bool("RATE_LIMIT_ENABLED", True)
RATE_LIMIT_UPLOAD_PER_MINUTE = _env_int("RATE_LIMIT_UPLOAD_PER_MINUTE", 20, minimum=1)
RATE_LIMIT_GPT_PER_MINUTE = _env_int("RATE_LIMIT_GPT_PER_MINUTE", 20, minimum=1)
RATE_LIMIT_COMPILE_PER_MINUTE = _env_int("RATE_LIMIT_COMPILE_PER_MINUTE", 10, minimum=1)
RATE_LIMIT_PAYMENT_PER_MINUTE = _env_int("RATE_LIMIT_PAYMENT_PER_MINUTE", 10, minimum=1)
RATE_LIMIT_TELEMETRY_PER_MINUTE = _env_int("RATE_LIMIT_TELEMETRY_PER_MINUTE", 120, minimum=1)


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

    if not OPENAI_API_KEY:
        problems.append("OPENAI_API_KEY missing (GPT endpoints will return 503)")
        logger.warning("OPENAI_API_KEY is not configured; AI endpoints will fail closed.")

    if not (RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET):
        problems.append("RAZORPAY_KEY_ID/SECRET missing (payments will return 503)")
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

    if not ADMIN_UIDS and not ADMIN_EMAILS:
        logger.warning("No ADMIN_UIDS/ADMIN_EMAILS configured; admin analytics will deny everyone.")

    logger.info(
        "Config: env=%s openai=%s razorpay=%s firebase_db=%s firebase_creds=%s "
        "admins_uids=%d admin_emails=%d origins=%d",
        APP_ENV,
        _redacted_presence(OPENAI_API_KEY),
        _redacted_presence(RAZORPAY_KEY_SECRET),
        _redacted_presence(FIREBASE_DATABASE_URL),
        _redacted_presence(
            FIREBASE_SERVICE_ACCOUNT_FILE or FIREBASE_SERVICE_ACCOUNT_JSON
            or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
        ),
        len(ADMIN_UIDS),
        len(ADMIN_EMAILS),
        len(ALLOWED_ORIGINS),
    )

    if APP_ENV == "production" and problems:
        logger.error("Production configuration has %d warning(s); affected endpoints fail closed.", len(problems))

    return problems
