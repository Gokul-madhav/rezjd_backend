"""Public pre-launch waitlist.

Anyone can join free with an email address.  A free signup never reserves a
founding plan: plans are recorded on the entry only by a verified payment
(see payment.verify_payment -> store.mark_waitlist_paid).
"""
import asyncio
import logging
import re
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from app import config
from app.auth import AuthUser, get_current_user
from app.deps import get_store_dep
from app.rate_limit import public_rate_limit, user_rate_limit
from app.services import payments
from app.services.email_policy import is_disposable_email, normalize_email
from app.services.payment_catalog import get_product
from app.services.store import AppStore, OrderNotFound

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/waitlist", tags=["waitlist"])

_EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[A-Za-z]{2,63}$")

WaitlistPlan = Literal["starter", "lite", "pro", "year", "undecided"]

_join_rate_limit = public_rate_limit("waitlist_join", config.RATE_LIMIT_WAITLIST_PER_MINUTE)


class WaitlistRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=320)
    plan: WaitlistPlan = "undecided"
    name: str = Field(default="", max_length=120)
    monthly_resumes: Optional[int] = Field(default=None, ge=1, le=500)
    source: str = Field(default="", max_length=60)

    @field_validator("email")
    @classmethod
    def _valid_email(cls, value: str) -> str:
        email = normalize_email(value)
        if not _EMAIL_RE.match(email):
            raise ValueError("Enter a valid email address.")
        return email

    @field_validator("name", "source")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        return " ".join(value.split())


class WaitlistResponse(BaseModel):
    ok: bool
    already_joined: bool


@router.post("", response_model=WaitlistResponse, dependencies=[Depends(_join_rate_limit)])
async def join_waitlist(payload: WaitlistRequest, store: AppStore = Depends(get_store_dep)):
    if is_disposable_email(payload.email):
        raise HTTPException(
            status_code=422,
            detail="Please use a permanent email address, not a temporary one.",
        )
    try:
        is_new = store.join_waitlist(
            email=payload.email,
            plan="undecided",  # only a verified payment reserves a plan
            name=payload.name,
            monthly_resumes=payload.monthly_resumes,
            source=payload.source,
        )
    except Exception as exc:
        logger.warning("Waitlist write failed", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not save your spot right now. Please try again in a minute.",
        ) from exc
    return WaitlistResponse(ok=True, already_joined=not is_new)


# ---------------------------------------------------------------------------
# Email-first founding checkout
#
# Visitors pay for a founding plan with just an email address.  The verified
# purchase is stored on their waitlist entry and granted to their account the
# first time they sign in with that (verified) email.
# ---------------------------------------------------------------------------
_checkout_rate_limit = public_rate_limit("waitlist_checkout", config.RATE_LIMIT_WAITLIST_PER_MINUTE)
_claim_rate_limit = user_rate_limit("waitlist_claim", config.RATE_LIMIT_WAITLIST_PER_MINUTE)


class CheckoutRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=320)
    product_id: str = Field(..., max_length=64)
    name: str = Field(default="", max_length=120)

    _valid_email = field_validator("email")(WaitlistRequest._valid_email.__func__)
    _clean_name = field_validator("name")(WaitlistRequest._clean_text.__func__)


class CheckoutResponse(BaseModel):
    order_id: str
    amount: int
    currency: str
    key_id: str
    product_id: str


class GuestVerifyRequest(BaseModel):
    razorpay_order_id: str = Field(..., min_length=1, max_length=64)
    razorpay_payment_id: str = Field(..., min_length=1, max_length=64)
    razorpay_signature: str = Field(..., min_length=1, max_length=256)


class GuestVerifyResponse(BaseModel):
    verified: bool
    product_id: str
    email: str


class ClaimResponse(BaseModel):
    claimed: int


SOLD_OUT = "All founding spots are taken. Join the waitlist to hear about launch pricing."


def _require_spot(store: AppStore, email: str | None) -> None:
    """Founding prices go to the first FOUNDING_SPOTS buyers; existing members can buy again."""
    try:
        if email and store.is_founding_buyer(email):
            return
        left = store.founding_spots()["left"]
    except Exception as exc:
        raise _unavailable(exc) from exc
    if left <= 0:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=SOLD_OUT)


class SpotsResponse(BaseModel):
    limit: int
    taken: int
    left: int
    open: bool


@router.get("/spots", response_model=SpotsResponse)
async def founding_spots(store: AppStore = Depends(get_store_dep)):
    """Public: founding spots left (drives the "only N left" counter)."""
    try:
        spots = store.founding_spots()
    except Exception:
        logger.warning("Spots read failed", exc_info=True)
        spots = {"limit": config.FOUNDING_SPOTS, "taken": 0, "left": config.FOUNDING_SPOTS}
    return SpotsResponse(**spots, open=config.FOUNDING_SALES_OPEN and spots["left"] > 0)


def _unavailable(exc: Exception | None = None) -> HTTPException:
    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Payments are temporarily unavailable.")


@router.post("/checkout", response_model=CheckoutResponse, dependencies=[Depends(_checkout_rate_limit)])
async def founding_checkout(payload: CheckoutRequest, store: AppStore = Depends(get_store_dep)):
    product = get_product(payload.product_id)
    if product is None or not product.founding:
        raise HTTPException(status_code=400, detail="Unknown founding plan.")
    if not config.FOUNDING_SALES_OPEN:
        raise HTTPException(status_code=403, detail="Founding plans are closed. See the current plans instead.")
    if is_disposable_email(payload.email):
        raise HTTPException(status_code=422, detail="Please use a permanent email address, not a temporary one.")
    _require_spot(store, payload.email)

    try:
        store.touch_waitlist(payload.email, payload.name, product.id)
        order = await asyncio.to_thread(
            payments.create_order, product, f"wl_{product.id}", f"guest:{payload.email}"
        )
    except payments.PaymentUnavailable as exc:
        raise _unavailable(exc) from exc
    except payments.PaymentGatewayError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Founding checkout failed", exc_info=True)
        raise _unavailable(exc) from exc

    order_id = str(order["id"])
    try:
        store.save_order({
            "order_id": order_id,
            "uid": None,
            "guest_email": payload.email,
            "product_id": product.id,
            "product": product.as_dict(),
            "amount": product.amount,
            "currency": product.currency,
            "status": "created",
            "created_at": order.get("created_at"),
            "receipt": order.get("receipt"),
        })
    except Exception as exc:
        logger.exception("Could not persist founding order %s", order_id)
        raise _unavailable(exc) from exc

    return CheckoutResponse(
        order_id=order_id,
        amount=int(order.get("amount", product.amount)),
        currency=str(order.get("currency", product.currency)),
        key_id=payments.public_key_id(),
        product_id=product.id,
    )


@router.post("/verify", response_model=GuestVerifyResponse, dependencies=[Depends(_checkout_rate_limit)])
async def founding_verify(payload: GuestVerifyRequest, store: AppStore = Depends(get_store_dep)):
    fail = HTTPException(status_code=400, detail="Payment verification failed.")
    try:
        order = store.get_order(payload.razorpay_order_id)
    except OrderNotFound as exc:
        raise HTTPException(status_code=404, detail="Payment order not found.") from exc
    except Exception as exc:
        raise _unavailable(exc) from exc

    email = order.get("guest_email")
    product = order.get("product")
    if not email or not isinstance(product, dict) or not product.get("founding"):
        raise HTTPException(status_code=404, detail="Payment order not found.")

    try:
        payments.verify_signature(payload.razorpay_order_id, payload.razorpay_payment_id, payload.razorpay_signature)
    except payments.SignatureMismatch as exc:
        raise fail from exc
    except payments.PaymentUnavailable as exc:
        raise _unavailable(exc) from exc

    try:
        gateway = await asyncio.to_thread(payments.fetch_order, payload.razorpay_order_id)
    except payments.PaymentUnavailable as exc:
        raise _unavailable(exc) from exc
    except payments.PaymentGatewayError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    try:
        ok = (
            str(gateway.get("id")) == payload.razorpay_order_id
            and int(gateway.get("amount", -1)) == int(order.get("amount", -2))
            and str(gateway.get("currency", "")) == str(order.get("currency", "INR"))
            and str(gateway.get("status", "")) in {"created", "attempted", "paid"}
        )
    except (TypeError, ValueError):
        ok = False
    if not ok:
        logger.warning("Founding order verification mismatch for %s", payload.razorpay_order_id)
        raise fail

    try:
        store.record_guest_purchase(email, payload.razorpay_order_id, product)
    except Exception as exc:
        logger.exception("Could not record founding purchase %s", payload.razorpay_order_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payment succeeded but saving it is delayed. Please contact support.",
        ) from exc
    try:
        store.mark_order_paid(payload.razorpay_order_id, payload.razorpay_payment_id)
    except Exception:
        logger.exception("Could not mark founding order paid: %s", payload.razorpay_order_id)

    return GuestVerifyResponse(verified=True, product_id=str(product.get("id")), email=email)


@router.post("/claim", response_model=ClaimResponse, dependencies=[Depends(_claim_rate_limit)])
async def claim_founding(user: AuthUser = Depends(get_current_user), store: AppStore = Depends(get_store_dep)):
    """Attach email-only founding purchases to the signed-in account.

    Only a Firebase-verified email can claim, so nobody can take a purchase
    made with an address they do not control.
    """
    if not user.email or not user.email_verified:
        return ClaimResponse(claimed=0)
    try:
        claimed = store.claim_guest_purchases(user.uid, normalize_email(user.email))
    except Exception as exc:
        logger.exception("Founding claim failed")
        raise _unavailable(exc) from exc
    return ClaimResponse(claimed=claimed)



# ---------------------------------------------------------------------------
# Anonymous funnel events (page views, clicks, failed payments)
# ---------------------------------------------------------------------------
WaitlistEvent = Literal[
    "view", "plan_click", "checkout_open", "payment_failed", "payment_cancelled", "try_free", "calculator",
]
_track_rate_limit = public_rate_limit("waitlist_track", config.RATE_LIMIT_TELEMETRY_PER_MINUTE)


class TrackRequest(BaseModel):
    event: WaitlistEvent
    visitor_id: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")


@router.post("/track", dependencies=[Depends(_track_rate_limit)])
async def track_waitlist(payload: TrackRequest, store: AppStore = Depends(get_store_dep)) -> dict:
    """Count a waitlist funnel step. Stores no personal data."""
    try:
        store.record_waitlist_event(payload.event, payload.visitor_id)
    except Exception:
        logger.warning("Waitlist event not recorded", exc_info=True)
        return {"ok": False}
    return {"ok": True}
