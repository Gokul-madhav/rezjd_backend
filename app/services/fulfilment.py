"""Deliver what a verified payment bought.

Two callers can report the same payment: the buyer's browser and the Razorpay
webhook.  Either may arrive first, or alone.  Every step is idempotent per
order id, so the purchase is granted exactly once.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from app.services.store import AppStore

logger = logging.getLogger(__name__)


def fulfil_order(
    store: AppStore, order: dict[str, Any], payment_id: str, email: Optional[str] = None
) -> dict[str, Any]:
    """Grant a stored order whose payment was verified by the caller.

    Raises if the purchase itself could not be saved, so the caller can retry.
    Returns the buyer's updated balance, or ``{}`` for an email-only purchase.
    """
    order_id = str(order["order_id"])
    product = order["product"]
    result: dict[str, Any] = {}

    if order.get("uid"):
        result = store.apply_purchase(order["uid"], order_id, product)
        email = (email or order.get("email") or "").strip().lower()
        if product.get("founding") and email:
            try:
                store.mark_waitlist_paid(
                    email,
                    str(product.get("id", "")).removeprefix("founding_"),
                    order["uid"],
                    order_id,
                    product.get("amount"),
                )
            except Exception:
                logger.warning("Could not mark waitlist entry paid", exc_info=True)
    else:
        # Bought with only an email: kept until the buyer signs in with it.
        store.record_guest_purchase(order["guest_email"], order_id, product)

    try:
        store.mark_order_paid(order_id, payment_id)
    except Exception:
        # Display state only; the purchase record prevents a double grant.
        logger.exception("Could not mark order paid: %s", order_id)
    return result
