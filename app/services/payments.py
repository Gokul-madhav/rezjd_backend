"""Razorpay gateway wrapper.

Only this module talks to Razorpay.  Failures are surfaced as sanitized
exceptions so gateway error strings (which can include internal details) never
reach the client.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import re
import threading
from typing import Any, Optional

from app import config
from app.services.payment_catalog import Product

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_client: Any = None


class PaymentUnavailable(RuntimeError):
    """Razorpay credentials/SDK are not available."""


class PaymentGatewayError(RuntimeError):
    """A Razorpay call failed."""

    def __init__(self, message: str, *, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class SignatureMismatch(RuntimeError):
    """The Razorpay signature did not match."""


def _get_client() -> Any:
    global _client
    if not (config.RAZORPAY_KEY_ID and config.RAZORPAY_KEY_SECRET):
        raise PaymentUnavailable("Razorpay is not configured.")
    if _client is None:
        with _lock:
            if _client is None:
                try:
                    import razorpay
                except Exception as exc:  # pragma: no cover - install guard
                    raise PaymentUnavailable("Razorpay SDK is unavailable.") from exc
                _client = razorpay.Client(
                    auth=(config.RAZORPAY_KEY_ID, config.RAZORPAY_KEY_SECRET)
                )
    return _client


def reset_for_tests() -> None:
    global _client
    with _lock:
        _client = None


_RECEIPT_RE = re.compile(r"[^A-Za-z0-9_\-]")


def _safe_receipt(receipt: str, fallback: str) -> str:
    cleaned = _RECEIPT_RE.sub("_", (receipt or "").strip())[:36]
    return cleaned or fallback


def create_order(product: Product, receipt: str, uid: str) -> dict[str, Any]:
    """Create a Razorpay order priced from the server catalog."""
    client = _get_client()
    data = {
        "amount": product.amount,
        "currency": product.currency,
        "receipt": _safe_receipt(receipt, f"rzp_{product.id}"),
        "notes": {
            "product_id": product.id,
            "uid": uid[:64],
        },
    }
    try:
        order = client.order.create(data, timeout=config.RAZORPAY_TIMEOUT_SECONDS)
    except Exception as exc:
        logger.warning("Razorpay order creation failed (%s)", type(exc).__name__)
        raise PaymentGatewayError("Could not create a payment order.") from exc

    if not isinstance(order, dict) or not order.get("id"):
        raise PaymentGatewayError("Payment gateway returned an invalid order.")
    return order


def fetch_order(order_id: str) -> dict[str, Any]:
    """Fetch an order so the server can verify amount/currency/state."""
    client = _get_client()
    try:
        order = client.order.fetch(
            order_id, timeout=config.RAZORPAY_TIMEOUT_SECONDS
        )
    except Exception as exc:
        logger.warning("Razorpay order fetch failed (%s)", type(exc).__name__)
        raise PaymentGatewayError("Could not verify the payment order.") from exc
    if not isinstance(order, dict):
        raise PaymentGatewayError("Payment gateway returned an invalid order.")
    return order


def verify_signature(order_id: str, payment_id: str, signature: str) -> None:
    """Validate ``HMAC-SHA256(order_id|payment_id, key_secret)``.

    Comparison is constant-time.  Raises :class:`SignatureMismatch` on failure.
    """
    if not (config.RAZORPAY_KEY_SECRET and order_id and payment_id and signature):
        raise SignatureMismatch("Missing payment verification fields.")
    if len(signature) > 256:
        raise SignatureMismatch("Invalid signature.")

    message = f"{order_id}|{payment_id}".encode("utf-8")
    expected = hmac.new(
        config.RAZORPAY_KEY_SECRET.encode("utf-8"),
        message,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected, signature.strip().lower()):
        raise SignatureMismatch("Payment signature verification failed.")


def verify_webhook_signature(body: bytes, signature: str) -> None:
    """Validate ``HMAC-SHA256(raw body, webhook secret)`` in constant time."""
    if not config.RAZORPAY_WEBHOOK_SECRET:
        raise PaymentUnavailable("The Razorpay webhook secret is not configured.")
    expected = hmac.new(
        config.RAZORPAY_WEBHOOK_SECRET.encode("utf-8"), body, hashlib.sha256
    ).hexdigest()
    received = (signature or "").strip().lower().encode("utf-8", "replace")
    if not hmac.compare_digest(expected.encode("ascii"), received):
        raise SignatureMismatch("Webhook signature verification failed.")


def public_key_id() -> str:
    if not config.RAZORPAY_KEY_ID:
        raise PaymentUnavailable("Razorpay is not configured.")
    return config.RAZORPAY_KEY_ID
