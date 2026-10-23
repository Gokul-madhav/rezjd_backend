"""Server-side billing, purchases, telemetry and analytics.

Everything that changes a user's credits or subscription lives here and is
performed inside a single Firebase transaction, so concurrent requests cannot
double-spend.  The client never supplies credits, subscription state or a
payment-success flag.
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from app import config
from app.services.db import Database, StoreUnavailable, get_database

_OPERATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_EMAIL_KEY_RE = re.compile(r"[.#$\[\]/]")


class BillingError(Exception):
    """Base class for expected billing failures."""


class InvalidOperationId(BillingError):
    pass


class InsufficientBalance(BillingError):
    pass


class OperationInFlight(BillingError):
    pass


class OperationAlreadyCompleted(BillingError):
    pass


class OrderNotFound(BillingError):
    pass


def _now_ms() -> int:
    return int(time.time() * 1000)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _user_path(uid: str) -> str:
    return f"users/{uid}"


def email_key(email: str) -> str:
    """Return a Firebase-safe, stable key for an email address."""
    return _EMAIL_KEY_RE.sub(",", email.strip().lower())


def subscription_is_active(subscription: Any, now_ms: Optional[int] = None) -> bool:
    sub = _as_dict(subscription)
    now = _now_ms() if now_ms is None else now_ms
    expires_at = _as_int(sub.get("expiresAt"), 0)
    resumes_left = _as_int(sub.get("resumesLeft"), 0)
    return bool(sub.get("planId")) and expires_at > now and resumes_left > 0


@dataclass(frozen=True)
class OperationResult:
    status: str            # "started" | "completed" | "in_flight"
    source: str            # "subscription" | "credits" | "none"
    charged: int
    operation_id: str
    result: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class FreeCreditResult:
    granted: bool
    already_claimed: bool
    credits: int


def _refund_locked(user: dict[str, Any], operation: dict[str, Any]) -> dict[str, Any]:
    """Refund a processing operation.  Caller holds the user transaction."""
    source = operation.get("source")
    charged = _as_int(operation.get("charged"), 0)
    if source == "credits" and charged > 0:
        user["credits"] = _as_int(user.get("credits"), 0) + charged
    elif source == "subscription":
        sub = _as_dict(user.get("subscription"))
        if sub.get("planId"):
            limit = _as_int(sub.get("resumeLimit"), 0)
            left = _as_int(sub.get("resumesLeft"), 0) + 1
            sub["resumesLeft"] = min(limit, left) if limit > 0 else left
            user["subscription"] = sub
    return user


class AppStore:
    def __init__(self, db: Optional[Database] = None) -> None:
        self._db = db

    @property
    def db(self) -> Database:
        if self._db is None:
            self._db = get_database()
        return self._db

    # ------------------------------------------------------------------
    # User balance / display state
    # ------------------------------------------------------------------
    def get_user_state(self, uid: str) -> dict[str, Any]:
        user = _as_dict(self.db.get(_user_path(uid)))
        subscription = user.get("subscription")
        return {
            "credits": _as_int(user.get("credits"), 0),
            "subscription": subscription if isinstance(subscription, dict) else None,
            "subscription_active": subscription_is_active(subscription),
        }

    # ------------------------------------------------------------------
    # Free credit
    # ------------------------------------------------------------------
    def claim_free_credit(self, uid: str, email: str, amount: int) -> FreeCreditResult:
        """Claim the one-time free credit.

        Step 1 atomically writes a per-email marker; only the first uid can own
        it.  Step 2 grants the credit through an idempotent user transaction
        keyed by the marker, so retries after a partial failure are safe.
        """
        key = email_key(email)
        now = _now_ms()
        claim: dict[str, Any] = {}

        def claim_marker(current: Any) -> Any:
            existing = _as_dict(current)
            if existing.get("uid"):
                claim["uid"] = existing["uid"]
                return current
            claim["uid"] = uid
            return {
                "uid": uid,
                "email": email.strip().lower(),
                "claimed_at": now,
            }

        self.db.transaction(f"freeCreditClaimed/{key}", claim_marker)

        if claim.get("uid") != uid:
            state = self.get_user_state(uid)
            return FreeCreditResult(
                granted=False, already_claimed=True, credits=state["credits"]
            )

        grant_key = f"freecredit:{key}"
        outcome: dict[str, Any] = {}

        def grant(current: Any) -> Any:
            user = _as_dict(current)
            grants = _as_dict(user.get("grants"))
            if grant_key in grants:
                outcome["granted"] = False
                outcome["already_granted"] = True
                return user
            grants[grant_key] = {
                "amount": amount,
                "email": email.strip().lower(),
                "granted_at": now,
            }
            user["grants"] = grants
            user["credits"] = _as_int(user.get("credits"), 0) + amount
            outcome["granted"] = True
            return user

        updated = _as_dict(self.db.transaction(_user_path(uid), grant))
        return FreeCreditResult(
            granted=bool(outcome.get("granted")),
            already_claimed=bool(outcome.get("already_granted")),
            credits=_as_int(updated.get("credits"), 0),
        )

    # ------------------------------------------------------------------
    # Billable operations
    # ------------------------------------------------------------------
    def begin_operation(
        self,
        uid: str,
        operation_id: Optional[str],
        *,
        kind: str = "analysis",
        cost: int = 1,
        metadata: Optional[dict[str, Any]] = None,
    ) -> OperationResult:
        if not operation_id:
            operation_id = uuid.uuid4().hex
        if not _OPERATION_ID_RE.match(operation_id):
            raise InvalidOperationId("Invalid operation id.")
        if cost < 0:
            raise ValueError("cost must be >= 0")

        now = _now_ms()
        lease_ms = config.OPERATION_LEASE_SECONDS * 1000
        outcome: dict[str, Any] = {}

        def mutate(current: Any) -> Any:
            user = _as_dict(current)
            operations = _as_dict(user.get("operations"))
            existing = operations.get(operation_id)

            if isinstance(existing, dict):
                status = existing.get("status")
                if status == "completed":
                    outcome.update(status="completed", source=existing.get("source", "none"),
                                   charged=_as_int(existing.get("charged"), 0),
                                   result=existing.get("result"))
                    return user
                if status == "processing":
                    started = _as_int(existing.get("started_at"), 0)
                    if now - started < lease_ms:
                        outcome.update(status="in_flight", source=existing.get("source", "none"),
                                       charged=_as_int(existing.get("charged"), 0))
                        return user
                    # Stale lease: refund, then charge again below.
                    user = _refund_locked(user, existing)
                    operations = _as_dict(user.get("operations"))
                elif status in {"reversed", "rejected"}:
                    # A retry after a refund is a new charge.
                    pass

            sub = _as_dict(user.get("subscription"))
            if subscription_is_active(sub, now):
                left = _as_int(sub.get("resumesLeft"), 0)
                sub["resumesLeft"] = max(0, left - 1)
                user["subscription"] = sub
                source = "subscription"
                charged = 0
            else:
                balance = _as_int(user.get("credits"), 0)
                if balance < cost:
                    outcome["status"] = "insufficient"
                    raise InsufficientBalance("Insufficient credits.")
                user["credits"] = balance - cost
                source = "credits"
                charged = cost

            attempts = 1
            if isinstance(existing, dict):
                attempts = _as_int(existing.get("attempts"), 1) + 1

            operations[operation_id] = {
                "id": operation_id,
                "kind": kind,
                "status": "processing",
                "source": source,
                "cost": cost,
                "charged": charged,
                "started_at": now,
                "updated_at": now,
                "attempts": attempts,
                "metadata": _as_dict(metadata),
            }
            # Bound the per-user operation history: drop the oldest finished
            # records first.  In-flight records are never pruned because they
            # still need to be refundable.
            excess = len(operations) - config.MAX_OPERATIONS_PER_USER
            if excess > 0:
                finished = sorted(
                    (
                        (_as_int(op.get("updated_at") or op.get("started_at"), 0), key)
                        for key, op in operations.items()
                        if key != operation_id
                        and isinstance(op, dict)
                        and op.get("status") in {"completed", "reversed", "rejected"}
                    )
                )
                for _, key in finished[:excess]:
                    operations.pop(key, None)
            user["operations"] = operations
            outcome.update(status="started", source=source, charged=charged)
            return user

        self.db.transaction(_user_path(uid), mutate)

        status = outcome.get("status", "started")
        if status == "in_flight":
            raise OperationInFlight("This operation is already running.")
        if status == "completed":
            return OperationResult(
                status="completed",
                source=outcome.get("source", "none"),
                charged=_as_int(outcome.get("charged"), 0),
                operation_id=operation_id,
                result=outcome.get("result") if isinstance(outcome.get("result"), dict) else None,
            )
        return OperationResult(
            status="started",
            source=outcome.get("source", "none"),
            charged=_as_int(outcome.get("charged"), 0),
            operation_id=operation_id,
            result=None,
        )

    def complete_operation(
        self,
        uid: str,
        operation_id: str,
        result: Optional[dict[str, Any]] = None,
    ) -> None:
        now = _now_ms()

        def mutate(current: Any) -> Any:
            user = _as_dict(current)
            operations = _as_dict(user.get("operations"))
            operation = operations.get(operation_id)
            if not isinstance(operation, dict):
                return user
            if operation.get("status") == "processing":
                operation["status"] = "completed"
                operation["completed_at"] = now
                operation["updated_at"] = now
                if isinstance(result, dict):
                    operation["result"] = result
                operations[operation_id] = operation
                user["operations"] = operations
            return user

        self.db.transaction(_user_path(uid), mutate)

    def reverse_operation(self, uid: str, operation_id: str, reason: str = "failed") -> None:
        """Refund a failed in-flight operation exactly once."""
        now = _now_ms()
        safe_reason = (reason or "failed")[:120]

        def mutate(current: Any) -> Any:
            user = _as_dict(current)
            operations = _as_dict(user.get("operations"))
            operation = operations.get(operation_id)
            if not isinstance(operation, dict):
                return user
            if operation.get("status") != "processing":
                return user
            user = _refund_locked(user, operation)
            operations = _as_dict(user.get("operations"))
            operation = dict(operations.get(operation_id) or operation)
            operation["status"] = "reversed"
            operation["reversed_at"] = now
            operation["updated_at"] = now
            operation["reason"] = safe_reason
            operations[operation_id] = operation
            user["operations"] = operations
            return user

        self.db.transaction(_user_path(uid), mutate)

    # ------------------------------------------------------------------
    # Payment orders / entitlements
    # ------------------------------------------------------------------
    def save_order(self, order: dict[str, Any]) -> None:
        order_id = str(order["order_id"])
        self.db.set(f"payments/orders/{order_id}", order)

    def get_order(self, order_id: str) -> dict[str, Any]:
        order = _as_dict(self.db.get(f"payments/orders/{order_id}"))
        if not order:
            raise OrderNotFound("Payment order not found.")
        return order

    def mark_order_paid(self, order_id: str, payment_id: str) -> None:
        self.db.update(
            f"payments/orders/{order_id}",
            {
                "status": "paid",
                "payment_id": payment_id,
                "paid_at": _now_ms(),
            },
        )

    def apply_purchase(
        self,
        uid: str,
        order_id: str,
        product: dict[str, Any],
    ) -> dict[str, Any]:
        """Idempotently grant the entitlement for a verified payment.

        The user's purchase record is the idempotency key.  Replaying a
        verified payment returns the current state without granting twice.
        """
        now = _now_ms()
        outcome: dict[str, Any] = {}
        kind = product["kind"]

        def mutate(current: Any) -> Any:
            user = _as_dict(current)
            purchases = _as_dict(user.get("purchases"))
            if order_id in purchases:
                outcome["granted"] = False
                return user

            if kind == "credits":
                credits = _as_int(product.get("credits"), 0)
                user["credits"] = _as_int(user.get("credits"), 0) + credits
                outcome["granted"] = True
            elif kind == "subscription":
                plan_id = str(product.get("plan_id") or "")
                duration_days = _as_int(product.get("duration_days"), 0)
                resume_limit = _as_int(product.get("resume_limit"), 0)
                if not plan_id or duration_days <= 0 or resume_limit <= 0:
                    raise BillingError("Invalid subscription product.")
                existing = _as_dict(user.get("subscription"))
                if (
                    existing.get("planId") == plan_id
                    and _as_int(existing.get("expiresAt"), 0) > now
                ):
                    base = _as_int(existing.get("expiresAt"), now)
                    existing["expiresAt"] = base + duration_days * 86_400_000
                    existing["resumesLeft"] = (
                        _as_int(existing.get("resumesLeft"), 0) + resume_limit
                    )
                    existing["resumeLimit"] = (
                        _as_int(existing.get("resumeLimit"), 0) + resume_limit
                    )
                    user["subscription"] = existing
                else:
                    user["subscription"] = {
                        "planId": plan_id,
                        "purchasedAt": now,
                        "expiresAt": now + duration_days * 86_400_000,
                        "resumesLeft": resume_limit,
                        "resumeLimit": resume_limit,
                    }
                outcome["granted"] = True
            else:  # pragma: no cover - catalog is validated
                raise BillingError("Unknown product kind.")

            purchases[order_id] = {
                "product_id": product.get("id"),
                "kind": kind,
                "amount": product.get("amount"),
                "currency": product.get("currency", "INR"),
                "granted_at": now,
            }
            user["purchases"] = purchases
            return user

        updated = _as_dict(self.db.transaction(_user_path(uid), mutate))
        return {
            "granted": bool(outcome.get("granted")),
            "credits": _as_int(updated.get("credits"), 0),
            "subscription": updated.get("subscription"),
        }

    # ------------------------------------------------------------------
    # Telemetry / analytics
    # ------------------------------------------------------------------
    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def record_visit(self, user_agent: str = "", path: str = "/") -> None:
        self.db.push(
            f"analytics/visits/{self._today()}",
            {
                "timestamp": _now_ms(),
                "ua": (user_agent or "")[:160],
                "path": (path or "/")[:120],
            },
        )

    def record_event(self, event_name: str, metadata: Optional[dict[str, Any]] = None) -> None:
        payload: dict[str, Any] = {"timestamp": _now_ms()}
        for key, value in _as_dict(metadata).items():
            if not isinstance(key, str) or len(key) > 40:
                continue
            if isinstance(value, (str, int, float, bool)):
                payload[key[:40]] = str(value)[:200] if isinstance(value, str) else value
        self.db.push(f"analytics/events/{event_name}", payload)

    def record_login(self, uid: str, email: Optional[str], is_new_user: bool) -> None:
        self.db.push(
            f"analytics/logins/{uid}",
            {
                "timestamp": _now_ms(),
                "email": (email or "")[:200],
                "isNewUser": bool(is_new_user),
            },
        )

    def record_resume_generated(self, uid: str) -> None:
        self.db.push(
            f"analytics/resumesGenerated/{self._today()}",
            {"timestamp": _now_ms(), "uid": uid[:128]},
        )

    def get_analytics(self) -> dict[str, Any]:
        raw = _as_dict(self.db.get("analytics"))
        return {
            "visits": _as_dict(raw.get("visits")),
            "events": _as_dict(raw.get("events")),
            "resumes": _as_dict(raw.get("resumesGenerated")),
            "logins": _as_dict(raw.get("logins")),
        }


def get_store() -> AppStore:
    return AppStore()
