"""RezJd API entry point.

Security-relevant behaviour lives in middleware here:

* explicit CORS allowlist (never ``*`` with credentials)
* JSON request-body size cap
* security response headers
* request logging without bodies or credentials
* sanitized 500 responses (details go to the server log only)
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import config
from app.db.session import DatabaseUnavailable, check_database, dispose_engine
from app.logging_config import configure_logging
from app.routers import (
    admin,
    admin_ai,
    admin_jobs,
    analyze,
    billing,
    career,
    dashboard,
    jobs,
    payment,
    questions,
    resume,
    resume_library,
    roast,
    suggestions,
    telemetry,
    waitlist,
    upload,
)
from app.services import scheduler
from app.services.db import StoreUnavailable

logger = logging.getLogger(__name__)

configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.validate_startup_config()
    logger.info("RezJd API starting (env=%s)", config.APP_ENV)
    if config.DATABASE_URL:
        try:
            from app.db.session import session_scope
            from app.services.jobs.ingestion_service import mark_orphaned_runs_failed

            with session_scope() as db:
                orphaned = mark_orphaned_runs_failed(db)
            if orphaned:
                logger.warning("Marked %d orphaned ingestion run(s) as failed on startup", orphaned)
        except Exception:
            logger.exception("Orphaned-run cleanup failed (API continues anyway)")
        try:
            scheduler.start()
        except Exception:
            logger.exception("Job scheduler failed to start (API continues without it)")
    yield
    scheduler.stop()
    dispose_engine()
    logger.info("RezJd API shutting down")


class SanitizedErrorMiddleware:
    """Turn unhandled exceptions into a generic JSON 500.

    Registered inside the outer middleware stack so CORS and security headers
    still apply to the error response.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            logger.exception(
                "Unhandled error on %s %s",
                scope.get("method", "?"),
                scope.get("path", "?"),
            )
            if started:
                raise
            response = JSONResponse(
                status_code=500, content={"detail": "Internal server error."}
            )
            await response(scope, receive, send)


class JsonBodyLimitMiddleware:
    """Reject oversized JSON bodies before they are parsed.

    Multipart uploads are exempt because ``/upload/*`` enforces its own byte
    cap while streaming the file.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path.startswith("/upload"):
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_bytes:
                    await _send_413(scope, send)
                    return
            except ValueError:
                pass

        # Buffer chunked bodies so the limit also applies without Content-Length.
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                break
            body = message.get("body", b"") or b""
            total += len(body)
            if total > self.max_bytes:
                await _send_413(scope, send)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break

        body_bytes = b"".join(chunks)
        delivered = False

        async def replay_receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


async def _send_413(scope: Scope, send: Send) -> None:
    response = JSONResponse(
        status_code=413, content={"detail": "Request body is too large."}
    )
    await response(scope, _empty_receive, send)


async def _empty_receive() -> Message:
    return {"type": "http.disconnect"}


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {k.lower() for k, _ in headers}
                additions = {
                    b"x-content-type-options": b"nosniff",
                    b"x-frame-options": b"DENY",
                    b"referrer-policy": b"no-referrer",
                    b"permissions-policy": b"geolocation=(), microphone=(), camera=()",
                    b"cross-origin-opener-policy": b"same-origin",
                }
                if config.APP_ENV == "production":
                    additions[b"strict-transport-security"] = (
                        b"max-age=31536000; includeSubDomains"
                    )
                headers.extend(
                    (key, value)
                    for key, value in additions.items()
                    if key not in existing
                )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_wrapper)


app = FastAPI(
    title="RezJd API",
    description="GPT-powered ATS-friendly resume builder with gap analysis and scoring.",
    version="1.0.0",
    lifespan=lifespan,
    # Keep interactive docs in development only.
    docs_url="/docs" if config.APP_ENV != "production" else None,
    redoc_url=None,
    openapi_url="/openapi.json" if config.APP_ENV != "production" else None,
)

# --- middleware (added inside-out; CORS is outermost) ----------------------
app.add_middleware(SanitizedErrorMiddleware)
app.add_middleware(
    JsonBodyLimitMiddleware, max_bytes=config.MAX_JSON_BODY_BYTES
)
app.add_middleware(SecurityHeadersMiddleware)


@app.middleware("http")
async def request_logging(request: Request, call_next: Callable[[Request], Awaitable]):
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    client = request.client.host if request.client else "unknown"
    logger.info(
        "%s %s -> %s (%.0f ms) client=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        client,
    )
    if request.url.path.startswith(("/admin", "/billing", "/payment", "/api/v1")):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


_origins = tuple(origin for origin in config.ALLOWED_ORIGINS if origin != "*")
if len(_origins) != len(config.ALLOWED_ORIGINS):
    logger.error("Wildcard CORS origin ignored; configure ALLOWED_ORIGINS explicitly.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Operation-ID", "X-Requested-With"],
    expose_headers=["X-Compile-Engine", "X-Compile-Attempts"],
    max_age=600,
)


@app.exception_handler(StoreUnavailable)
async def _store_unavailable_handler(request: Request, exc: StoreUnavailable):
    logger.error("Persistence unavailable on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "This service is temporarily unavailable. Please try again."},
    )


@app.exception_handler(DatabaseUnavailable)
async def _database_unavailable_handler(request: Request, exc: DatabaseUnavailable):
    # Never include the connection string or driver error in the response.
    logger.error("Career database unavailable on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "Career Workspace data is temporarily unavailable. Please try again."},
    )


@app.exception_handler(SQLAlchemyError)
async def _sqlalchemy_error_handler(request: Request, exc: SQLAlchemyError):
    logger.error(
        "Database error on %s (%s)", request.url.path, type(exc).__name__
    )
    return JSONResponse(
        status_code=503,
        content={"detail": "Career Workspace data is temporarily unavailable. Please try again."},
    )


app.include_router(upload.router)
app.include_router(analyze.router)
app.include_router(questions.router)
app.include_router(suggestions.router)
app.include_router(resume.router)
app.include_router(roast.router)
app.include_router(payment.router)
app.include_router(billing.router)
app.include_router(admin.router)
app.include_router(telemetry.router)
app.include_router(waitlist.router)
app.include_router(career.router, prefix="/api/v1")
app.include_router(resume_library.router, prefix="/api/v1")
app.include_router(jobs.router, prefix="/api/v1")
app.include_router(admin_jobs.router, prefix="/api/v1")
app.include_router(admin_ai.router, prefix="/api/v1")
app.include_router(dashboard.router, prefix="/api/v1")


@app.get("/")
def root():
    return {"status": "ok", "message": "RezJd API is running."}


@app.get("/healthz")
@app.get("/health", include_in_schema=False)
def healthz():
    """Liveness probe that never discloses configuration values."""
    return {
        "status": "ok",
        "env": config.APP_ENV,
        "store": config.STORE_BACKEND,
    }


@app.get("/healthz/database")
def healthz_database():
    """Secret-free PostgreSQL connectivity check for the Career Workspace."""
    report = check_database()
    code = 503 if report.get("status") == "unavailable" else 200
    return JSONResponse(status_code=code, content=report)
