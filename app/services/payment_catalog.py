"""Server-side product catalog for Razorpay payments.

The client sends a product id (or, for backward compatibility, a paise amount).
Prices and entitlements always come from this table -- never from the request.
The legacy amounts map uniquely to a product, so old clients keep working.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass(frozen=True)
class Product:
    id: str
    label: str
    kind: str                 # "credits" | "subscription"
    amount: int               # paise
    currency: str = "INR"
    credits: int = 0
    plan_id: Optional[str] = None
    duration_days: int = 0
    resume_limit: int = 0
    founding: bool = False    # waitlist-only founding plan

    def as_dict(self) -> dict:
        return asdict(self)


PRODUCTS: dict[str, Product] = {
    "credit_single": Product(
        id="credit_single",
        label="1 credit",
        kind="credits",
        amount=2_000,
        credits=1,
    ),
    "credit_pack_10": Product(
        id="credit_pack_10",
        label="10 credits",
        kind="credits",
        amount=18_000,
        credits=10,
    ),
    "plan_weekly": Product(
        id="plan_weekly",
        label="Weekly plan",
        kind="subscription",
        amount=30_000,
        plan_id="weekly",
        duration_days=7,
        resume_limit=20,
    ),
    "plan_monthly": Product(
        id="plan_monthly",
        label="Monthly plan",
        kind="subscription",
        amount=75_000,
        plan_id="monthly",
        duration_days=30,
        resume_limit=60,
    ),
    # --- Founding plans: sold only while the waitlist is open (and, after
    # launch, as renewals to existing founding members for 12 months).
    "founding_starter": Product(
        id="founding_starter",
        label="Founding Starter pack (10 credits)",
        kind="credits",
        amount=12_900,
        credits=10,
        founding=True,
    ),
    "founding_lite": Product(
        id="founding_lite",
        label="Founding Lite (1 month)",
        kind="subscription",
        amount=15_000,
        plan_id="founding_lite",
        duration_days=30,
        resume_limit=15,
        founding=True,
    ),
    "founding_pro": Product(
        id="founding_pro",
        label="Founding Pro (1 month)",
        kind="subscription",
        amount=49_900,
        plan_id="founding_pro",
        duration_days=30,
        resume_limit=50,
        founding=True,
    ),
    "founding_year": Product(
        id="founding_year",
        label="Founding Year (12 months)",
        kind="subscription",
        amount=549_900,
        plan_id="founding_year",
        duration_days=365,
        resume_limit=600,
        founding=True,
    ),
}

# Legacy clients send only an amount.  Each amount maps to exactly one
# product; anything else is rejected.
_AMOUNT_INDEX: dict[int, Product] = {}
for _product in PRODUCTS.values():
    if _product.amount in _AMOUNT_INDEX:  # pragma: no cover - protects the table
        raise RuntimeError("Duplicate product amount in payment catalog")
    _AMOUNT_INDEX[_product.amount] = _product


def get_product(product_id: str) -> Optional[Product]:
    return PRODUCTS.get((product_id or "").strip())


def product_for_legacy_amount(amount_paise: int) -> Optional[Product]:
    try:
        return _AMOUNT_INDEX.get(int(amount_paise))
    except (TypeError, ValueError):
        return None


def resolve_product(product_id: Optional[str], amount_paise: Optional[int]) -> Optional[Product]:
    """Resolve a product from the new id field or the legacy amount field."""
    if product_id:
        return get_product(product_id)
    if amount_paise is not None:
        return product_for_legacy_amount(amount_paise)
    return None


def list_products() -> list[dict]:
    return [p.as_dict() for p in PRODUCTS.values()]
