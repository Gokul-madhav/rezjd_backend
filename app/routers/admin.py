"""Administrator-only endpoints (deny by default)."""
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth import AuthUser, require_admin
from app.deps import get_store_dep
from app.services.store import AppStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/analytics")
async def get_analytics(
    admin: AuthUser = Depends(require_admin),
    store: AppStore = Depends(get_store_dep),
) -> dict[str, Any]:
    """Return the raw analytics buckets consumed by the admin dashboard.

    Auth resolves identity from a verified Firebase token and authorizes via a
    server-side allowlist / trusted custom claim.  There is no client-editable
    role field and no self-grant path.
    """
    try:
        return store.get_analytics()
    except Exception:
        logger.exception("Admin analytics read failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Analytics are temporarily unavailable.",
        )
