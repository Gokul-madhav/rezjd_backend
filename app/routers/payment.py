"""Razorpay payment endpoints (authenticated, server-priced)."""
import asyncio
import logging
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app import config
from app.auth import AuthUser, get_current_user
from app.deps import get_store_dep
from app.rate_limit import user_rate_limit
from app.services import payments
from app.services.payment_catalog import resolve_product
from app.services.store import AppStore, OrderNotFound

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/payment", tags=["payment"])

_payment_rate_limit = user_rate_limit(
    "payment", config.RATE_LIMIT_PAYMENT_PER_MINUTE
)


class CreateOrderRequest(BaseModel):
    product_id: Optional[str] = Field(default=None, max_length=64)
    # Legacy clients send a raw paise amount.  It is accepted only when it
    # maps unambiguously to a catalog product.
    amount: Optional[int] = Field(default=None, ge=1, le=10_000_000)
    currency: Optional[str] = Field(default=None, max_length=8)
    receipt: str = Field(default="receipt_auto", max_length=64)


class CreateOrderResponse(BaseModel):
    order_id: str
    amount: int
    currency: str
    key_id: str
    product_id: str


class VerifyPaymentRequest(BaseModel):
    razorpay_order_id: str = Field(..., min_length=4, max_length=128)
    razorpay_payment_id: str = Field(..., min_length=4, max_length=128)
    razorpay_signature: str = Field(..., min_length=8, max_length=256)


class VerifyPaymentResponse(BaseModel):
    verified: bool
    product_id: Optional[str] = None
    granted: bool = False
    credits: Optional[int] = None
    subscription: Optional[dict] = None



def _int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

@router.post(
    "/create-order",
    response_model=CreateOrderResponse,
    dependencies=[Depends(_payment_rate_limit)],
)
async def create_order(
    payload: CreateOrderRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
):
    """Create a Razorpay order priced from the server-side catalog."""
    product = resolve_product(payload.product_id, payload.amount)
    if product is None:
        raise HTTPException(
            status_code=400,
            detail="Unknown product. Please refresh the page and try again.",
        )
    if payload.amount is not None and int(payload.amount) != product.amount:
        raise HTTPException(
            status_code=400,
            detail="Product price does not match the catalog.",
        )
    if payload.currency and payload.currency.upper() != product.currency:
        raise HTTPException(status_code=400, detail="Unsupported currency.")

    if product.founding and not config.FOUNDING_SALES_OPEN:
        # After launch, founding prices are renewals for existing members only.
        since = store.founding_since(user.uid)
        window_ms = config.FOUNDING_RENEWAL_DAYS * 86_400_000
        if not since or time.time() * 1000 - since > window_ms:
            raise HTTPException(
                status_code=403,
                detail="Founding plans are closed. See the current plans instead.",
            )

    if product.founding and not store.founding_since(user.uid):
        from app.routers.waitlist import _require_spot  # local import avoids a cycle
        _require_spot(store, (user.email or "").strip().lower() or None)

    try:
        order = await asyncio.to_thread(
            payments.create_order, product, payload.receipt, user.uid
        )
    except payments.PaymentUnavailable as exc:
        logger.error("Payment unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payments are temporarily unavailable.",
        ) from exc
    except payments.PaymentGatewayError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc

    order_id = str(order["id"])
    try:
        store.save_order(
            {
                "order_id": order_id,
                "uid": user.uid,
                "product_id": product.id,
                "product": product.as_dict(),
                "amount": product.amount,
                "currency": product.currency,
                "status": "created",
                "created_at": order.get("created_at"),
                "receipt": order.get("receipt") or payload.receipt,
            }
        )
    except Exception:
        logger.exception("Could not persist payment order %s", order_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payments are temporarily unavailable.",
        )

    return CreateOrderResponse(
        order_id=order_id,
        amount=int(order.get("amount", product.amount)),
        currency=str(order.get("currency", product.currency)),
        key_id=payments.public_key_id(),
        product_id=product.id,
    )


@router.post(
    "/verify-payment",
    response_model=VerifyPaymentResponse,
    dependencies=[Depends(_payment_rate_limit)],
)
async def verify_payment(
    payload: VerifyPaymentRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
):
    """Verify the signature and gateway order, then grant the entitlement once."""
    try:
        order = store.get_order(payload.razorpay_order_id)
    except OrderNotFound as exc:
        raise HTTPException(status_code=404, detail="Payment order not found.") from exc
    except Exception:
        logger.exception("Could not read payment order")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payments are temporarily unavailable.",
        )

    # Orders are bound to the authenticated owner.  Do not reveal whether
    # someone else's order exists.
    if order.get("uid") != user.uid:
        raise HTTPException(status_code=404, detail="Payment order not found.")

    try:
        payments.verify_signature(
            payload.razorpay_order_id,
            payload.razorpay_payment_id,
            payload.razorpay_signature,
        )
    except payments.SignatureMismatch as exc:
        logger.info("Rejected payment signature for order %s", payload.razorpay_order_id)
        raise HTTPException(status_code=400, detail="Payment verification failed.") from exc
    except payments.PaymentUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payments are temporarily unavailable.",
        ) from exc

    # Verify the order as recorded by Razorpay: amount, currency and state.
    try:
        gateway_order = await asyncio.to_thread(
            payments.fetch_order, payload.razorpay_order_id
        )
    except payments.PaymentUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payments are temporarily unavailable.",
        ) from exc
    except payments.PaymentGatewayError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    try:
        gateway_amount = int(gateway_order.get("amount", -1))
        gateway_currency = str(gateway_order.get("currency", ""))
        gateway_status = str(gateway_order.get("status", ""))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Payment verification failed.") from exc

    if (
        str(gateway_order.get("id")) != payload.razorpay_order_id
        or gateway_amount != int(order.get("amount", -1))
        or gateway_currency != str(order.get("currency", "INR"))
        or gateway_status not in {"created", "attempted", "paid"}
    ):
        logger.warning(
            "Order verification mismatch for %s (amount=%s currency=%s status=%s)",
            payload.razorpay_order_id,
            gateway_amount,
            gateway_currency,
            gateway_status,
        )
        raise HTTPException(status_code=400, detail="Payment verification failed.")

    product = order.get("product")
    if not isinstance(product, dict):
        raise HTTPException(status_code=400, detail="Payment verification failed.")

    try:
        granted = store.apply_purchase(user.uid, payload.razorpay_order_id, product)
    except Exception:
        logger.exception("Could not grant entitlement for %s", payload.razorpay_order_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Payment succeeded but activation is delayed. Please contact support.",
        )

    if product.get("founding") and user.email:
        try:
            store.mark_waitlist_paid(
                user.email.strip().lower(),
                str(product.get("id", "")).removeprefix("founding_"),
                user.uid,
                payload.razorpay_order_id,
                _int_or_none(product.get("amount")),
            )
        except Exception:
            logger.warning("Could not mark waitlist entry paid", exc_info=True)

    try:
        store.mark_order_paid(payload.razorpay_order_id, payload.razorpay_payment_id)
    except Exception:
        # The purchase record is the idempotency key; a retry will not double-grant.
        logger.exception("Could not mark order paid: %s", payload.razorpay_order_id)

    return VerifyPaymentResponse(
        verified=True,
        product_id=product.get("id"),
        granted=bool(granted.get("granted")),
        credits=granted.get("credits"),
        subscription=granted.get("subscription") if isinstance(granted.get("subscription"), dict) else None,
    )
