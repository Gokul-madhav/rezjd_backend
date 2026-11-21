"""Administrator-only endpoints (deny by default)."""
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app import config
from app.auth import AuthUser, require_admin
from app.deps import get_store_dep
from app.services.payment_catalog import get_product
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


_FUNNEL_EVENTS = (
    "view", "plan_click", "checkout_open", "checkout_started",
    "payment_failed", "payment_cancelled", "paid", "joined", "try_free", "calculator",
)


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _entry_payments(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Every verified founding payment on a waitlist entry (signed-in or email-only)."""
    found: dict[str, dict[str, Any]] = {}
    for order_id, item in (entry.get("pendingOrders") or {}).items():
        item = item if isinstance(item, dict) else {}
        product = item.get("product") if isinstance(item.get("product"), dict) else {}
        found[order_id] = {
            "order_id": order_id,
            "plan": str(product.get("id", "")).removeprefix("founding_") or entry.get("plan"),
            "amount": _int(product.get("amount")),
            "at": _int(item.get("paidAt")),
            "claimed": bool(item.get("claimed")),
        }
    for order_id, item in (entry.get("orders") or {}).items():
        if order_id in found:
            continue
        if isinstance(item, dict):
            plan, amount, at = item.get("plan") or entry.get("plan"), _int(item.get("amount")), _int(item.get("paidAt"))
        else:  # older rows stored only the timestamp
            plan, amount, at = entry.get("plan"), 0, _int(item)
        if not amount:
            product = get_product(f"founding_{plan}")
            amount = product.amount if product else 0
        found[order_id] = {"order_id": order_id, "plan": plan, "amount": amount, "at": at, "claimed": True}
    return sorted(found.values(), key=lambda p: p["at"])


def _entry_status(entry: dict[str, Any], payments_: list[dict[str, Any]]) -> str:
    if payments_:
        return "paid_unclaimed" if any(not p["claimed"] for p in payments_) else "paid"
    if entry.get("checkoutStartedAt"):
        return "checkout_abandoned"
    return "joined"


@router.get("/waitlist")
async def get_waitlist(
    admin: AuthUser = Depends(require_admin),
    store: AppStore = Depends(get_store_dep),
    days: int = Query(30, ge=1, le=365),
) -> dict[str, Any]:
    """Waitlist summary: funnel counts, revenue, a daily breakdown and every entry."""
    try:
        entries = store.list_waitlist()
        stats = store.get_waitlist_stats()
    except Exception:
        logger.exception("Admin waitlist read failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Waitlist is temporarily unavailable.",
        )

    by_plan: dict[str, int] = {}
    paid_by_plan: dict[str, dict[str, int]] = {}
    by_status: dict[str, int] = {}
    revenue = paid_count = buyers = 0
    rows = []
    for entry in entries:
        plan = str(entry.get("plan") or "undecided")
        by_plan[plan] = by_plan.get(plan, 0) + 1
        pays = _entry_payments(entry)
        state = _entry_status(entry, pays)
        by_status[state] = by_status.get(state, 0) + 1
        if pays:
            buyers += 1
        for pay in pays:
            bucket = paid_by_plan.setdefault(str(pay["plan"]), {"count": 0, "revenue": 0})
            bucket["count"] += 1
            bucket["revenue"] += pay["amount"]
            revenue += pay["amount"]
            paid_count += 1
        rows.append({
            "email": entry.get("email"),
            "name": entry.get("name") or "",
            "plan": plan,
            "source": entry.get("source") or "",
            "monthlyResumes": entry.get("monthlyResumes"),
            "joinedAt": _int(entry.get("joinedAt")),
            "updatedAt": _int(entry.get("updatedAt")),
            "checkoutPlan": entry.get("checkoutPlan"),
            "checkoutStartedAt": _int(entry.get("checkoutStartedAt")) or None,
            "checkoutAttempts": _int(entry.get("checkoutAttempts")),
            "status": state,
            "paid": bool(pays),
            "amountPaid": sum(p["amount"] for p in pays),
            "payments": pays,
            "uid": entry.get("uid"),
        })

    # Event counters, all time and per day (newest first, last `days` days).
    day_stats = stats.get("days", {})
    visitors = stats.get("visitors", {})
    totals = {event: 0 for event in _FUNNEL_EVENTS}
    for counts in day_stats.values():
        for event in _FUNNEL_EVENTS:
            totals[event] += _int(counts.get(event))
    unique_all = len({vid for ids in visitors.values() for vid in ids})

    today = datetime.now(timezone.utc).date()
    daily = []
    for offset in range(days):
        key = (today - timedelta(days=offset)).isoformat()
        counts = day_stats.get(key, {})
        daily.append({
            "date": key,
            "visitors": len(visitors.get(key, [])),
            "revenue": _int(counts.get("revenue")),
            **{event: _int(counts.get(event)) for event in _FUNNEL_EVENTS},
        })

    since = (today - timedelta(days=6)).isoformat()
    week = [d for d in daily if d["date"] >= since]

    return {
        "total": len(entries),
        "by_plan": by_plan,
        "entries": rows,
        "summary": {
            "page_views": totals["view"],
            "unique_visitors": unique_all,
            "joined": len(entries),
            "plan_clicks": totals["plan_click"],
            "checkout_opened": totals["checkout_open"],
            "checkout_started": totals["checkout_started"],
            "payment_failed": totals["payment_failed"],
            "payment_cancelled": totals["payment_cancelled"],
            "payments": paid_count,
            "buyers": buyers,
            "revenue": revenue,
            "unclaimed": by_status.get("paid_unclaimed", 0),
            "abandoned": by_status.get("checkout_abandoned", 0),
            "try_free_clicks": totals["try_free"],
            "calculator_uses": totals["calculator"],
            "views_7d": sum(d["view"] for d in week),
            "visitors_7d": sum(d["visitors"] for d in week),
            "joined_7d": sum(1 for e in rows if e["joinedAt"] and datetime.fromtimestamp(e["joinedAt"] / 1000, timezone.utc).date().isoformat() >= since),
            "revenue_7d": sum(d["revenue"] for d in week),
        },
        "by_status": by_status,
        "paid_by_plan": paid_by_plan,
        "daily": daily,
        "sales_open": config.FOUNDING_SALES_OPEN,
        "spots": {"limit": config.FOUNDING_SPOTS, "taken": buyers, "left": max(0, config.FOUNDING_SPOTS - buyers)},
    }
