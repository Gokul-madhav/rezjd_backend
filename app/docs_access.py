"""Password-protected API docs for production.

Outside production FastAPI serves /docs itself, without a password. In
production the docs are off unless ENABLE_DOCS is true and DOCS_PASSWORD is
long enough; the browser then asks for DOCS_USERNAME and DOCS_PASSWORD.
"""
from __future__ import annotations

import secrets

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from app import config, rate_limit

_basic = HTTPBasic(realm="RezJd API docs")
_ATTEMPTS_PER_MINUTE = 20


def require_docs_password(
    request: Request, credentials: HTTPBasicCredentials = Depends(_basic)
) -> None:
    # Counted before the comparison, so guessing is slowed down.
    rate_limit.public_rate_limit("docs", _ATTEMPTS_PER_MINUTE)(request)
    name_ok = secrets.compare_digest(
        credentials.username.encode(), config.DOCS_USERNAME.encode()
    )
    password_ok = secrets.compare_digest(
        credentials.password.encode(), config.DOCS_PASSWORD.encode()
    )
    if not (config.docs_password_ok() and name_ok and password_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": 'Basic realm="RezJd API docs"'},
        )


def install_protected_docs(app: FastAPI) -> bool:
    """Add /docs and /openapi.json behind the password; True if they were added."""
    if not (config.APP_ENV == "production" and config.ENABLE_DOCS and config.docs_password_ok()):
        return False
    protected = [Depends(require_docs_password)]

    @app.get("/openapi.json", include_in_schema=False, dependencies=protected)
    def openapi_schema():
        return app.openapi()

    @app.get("/docs", include_in_schema=False, dependencies=protected)
    def swagger_ui():
        return get_swagger_ui_html(openapi_url="/openapi.json", title=f"{app.title} - docs")

    return True
