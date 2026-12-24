"""Billing helpers exposed to the authenticated client.

The client may *read* its balance and *request* the one-time free credit; it can
never set credits, activate a subscription or mark a payment successful.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app import config
from app.auth import AuthUser, get_current_user
from app.deps import get_store_dep
from app.rate_limit import user_rate_limit
from app.services.email_policy import is_disposable_email
from app.services.payment_catalog import list_products
from app.services.store import AppStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/billing", tags=["billing"])


class BillingStateResponse(BaseModel):
    credits: int
    subscription: dict | None = None
    subscription_active: bool
    founding_price_until: int | None = None


class FreeCreditResponse(BaseModel):
    granted: bool
    already_claimed: bool
    credits: int


@router.get("/state", response_model=BillingStateResponse)
def get_state(
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
):
    """Return the server-authoritative balance for display."""
    state = store.get_user_state(user.uid)
    return BillingStateResponse(**state)


@router.post(
    "/claim-free-credit",
    response_model=FreeCreditResponse,
    dependencies=[
        Depends(user_rate_limit("free_credit", config.RATE_LIMIT_PAYMENT_PER_MINUTE))
    ],
)
def claim_free_credit(
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
):
    """Grant the one-time free credit, server-side and idempotently."""
    if not user.email:
        raise HTTPException(
            status_code=400,
            detail="Your account has no email address; the free credit is unavailable.",
        )
    if not user.email_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Verify your email address to claim the free credit.",
        )
    if is_disposable_email(user.email):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Disposable email providers are not eligible for the free credit.",
        )
    if config.FREE_CREDIT_AMOUNT <= 0:
        raise HTTPException(status_code=404, detail="The free credit is unavailable.")

    try:
        result = store.claim_free_credit(
            user.uid, user.email, config.FREE_CREDIT_AMOUNT
        )
    except Exception:
        logger.exception("Free credit claim failed for uid=%s", user.uid)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not apply the free credit right now. Please try again.",
        )

    return FreeCreditResponse(
        granted=result.granted,
        already_claimed=result.already_claimed,
        credits=result.credits,
    )


@router.get("/products")
def get_products():
    """Public price catalog (prices are not secret; entitlements are)."""
    return {"products": list_products()}
