"""
Razorpay payment endpoints.

POST /payment/create-order   — create a Razorpay order (returns order_id)
POST /payment/verify-payment — verify the payment signature server-side
"""

import hmac
import hashlib
import razorpay
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET

router = APIRouter(prefix="/payment", tags=["payment"])

# Initialise the Razorpay client once at import time
_client = razorpay.Client(auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET))


# ── Request / Response models ──────────────────────────────────────────────────

class CreateOrderRequest(BaseModel):
    amount: int = Field(..., ge=100, description="Amount in paise (min 100 = ₹1)")
    currency: str = Field(default="INR")
    receipt: str = Field(default="receipt_auto")


class CreateOrderResponse(BaseModel):
    order_id: str
    amount: int
    currency: str
    key_id: str


class VerifyPaymentRequest(BaseModel):
    razorpay_order_id: str
    razorpay_payment_id: str
    razorpay_signature: str


class VerifyPaymentResponse(BaseModel):
    verified: bool


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/create-order", response_model=CreateOrderResponse)
async def create_order(payload: CreateOrderRequest):
    """Create a Razorpay order and return order details to the frontend."""
    if payload.amount < 100:
        raise HTTPException(status_code=400, detail="Amount must be at least 100 paise (₹1).")

    try:
        order = _client.order.create({
            "amount": payload.amount,
            "currency": payload.currency,
            "receipt": payload.receipt,
        })
    except razorpay.errors.BadRequestError as exc:
        raise HTTPException(status_code=400, detail=f"Razorpay error: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to create order: {exc}")

    return CreateOrderResponse(
        order_id=order["id"],
        amount=order["amount"],
        currency=order["currency"],
        key_id=RAZORPAY_KEY_ID,
    )


@router.post("/verify-payment", response_model=VerifyPaymentResponse)
async def verify_payment(payload: VerifyPaymentRequest):
    """Verify Razorpay payment signature using HMAC-SHA256."""
    if not payload.razorpay_order_id or not payload.razorpay_payment_id or not payload.razorpay_signature:
        raise HTTPException(status_code=400, detail="Missing required payment fields.")

    # Build the expected signature:  HMAC-SHA256(order_id|payment_id, secret)
    message = f"{payload.razorpay_order_id}|{payload.razorpay_payment_id}"
    generated_signature = hmac.new(
        RAZORPAY_KEY_SECRET.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(generated_signature, payload.razorpay_signature):
        raise HTTPException(status_code=400, detail="Payment signature verification failed.")

    return VerifyPaymentResponse(verified=True)
