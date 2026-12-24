"""Server-side billing, purchases, telemetry and analytics.

Everything that changes a user's credits or subscription lives here and is
performed inside a single Firebase transaction, so concurrent requests cannot
double-spend.  The client never supplies credits, subscription state or a
payment-success flag.
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from app import config
from app.services.db import Database, StoreUnavailable, get_database

logger = logging.getLogger(__name__)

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


class AnalysisRequired(BillingError):
    """A follow-up AI step was requested without a matching paid analysis."""


class UsageLimitReached(BillingError):
    """A per-analysis or daily AI allowance is used up (message is user-safe)."""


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


def input_fingerprint(resume_text: str, jd_text: str) -> str:
    """Identify one resume + job description pair, ignoring whitespace changes."""
    parts = (" ".join((text or "").split()) for text in (resume_text, jd_text))
    return hashlib.sha256("\x00".join(parts).encode("utf-8", "replace")).hexdigest()


# ---------------------------------------------------------------------------
# Plans
#
# A user can hold several plans at once.  ``subscription`` is the plan in use,
# in the shape clients have always read; any others sit beside it under
# ``subscription.otherPlans``, keyed by the plan's ``ref``.  Every plan keeps
# its own expiry and remaining resumes, and the one that expires first is used
# first so buying another plan never shortens or empties an existing one.
# ---------------------------------------------------------------------------
def _plan_usable(plan: dict[str, Any], now: int) -> bool:
    return (
        bool(plan.get("planId"))
        and _as_int(plan.get("expiresAt"), 0) > now
        and _as_int(plan.get("resumesLeft"), 0) > 0
    )


def _load_plans(subscription: Any) -> list[dict[str, Any]]:
    """Every stored plan, the current one first.  Each has a unique ``ref``."""
    current = _as_dict(subscription)
    others = _as_dict(current.pop("otherPlans", None))
    plans = []
    if current.get("planId"):
        # Plans bought before refs existed.
        current["ref"] = current.get("ref") or f"plan_{_as_int(current.get('purchasedAt'), 0)}"
        plans.append(current)
    for ref, plan in others.items():
        plan = _as_dict(plan)
        if plan.get("planId"):
            plans.append({**plan, "ref": ref})
    return plans


def _arrange_plans(plans: list[dict[str, Any]], now: int) -> Optional[dict[str, Any]]:
    """Choose the plan to use now and return the ``subscription`` node."""
    if not plans:
        return None

    def priority(plan: dict[str, Any]) -> tuple[int, int]:
        expires = _as_int(plan.get("expiresAt"), 0)
        if _plan_usable(plan, now):
            return (0, expires)
        # Nothing usable: show an unexpired plan, else the latest to expire.
        return (1, expires) if expires > now else (2, -expires)

    current, *rest = sorted(plans, key=priority)
    node = dict(current)
    others = {p["ref"]: p for p in rest if _as_int(p.get("expiresAt"), 0) > now}
    if others:
        node["otherPlans"] = others
    return node


def subscription_is_active(subscription: Any, now_ms: Optional[int] = None) -> bool:
    now = _now_ms() if now_ms is None else now_ms
    return any(_plan_usable(plan, now) for plan in _load_plans(subscription))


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


def founding_price_until(since: Any) -> Optional[int]:
    """When a member's founding price lock ends (ms), counted from their first founding payment."""
    since = _as_int(since, 0)
    return since + config.FOUNDING_RENEWAL_DAYS * 86_400_000 if since else None


def _refund_locked(
    user: dict[str, Any], operation: dict[str, Any], now: int
) -> dict[str, Any]:
    """Refund a processing operation.  Caller holds the user transaction."""
    source = operation.get("source")
    charged = _as_int(operation.get("charged"), 0)
    if source == "credits" and charged > 0:
        user["credits"] = _as_int(user.get("credits"), 0) + charged
    elif source == "subscription":
        plans = _load_plans(user.get("subscription"))
        # Operations started before refs existed belong to the current plan.
        ref = operation.get("plan_ref") or (plans[0]["ref"] if plans else None)
        plan = next((p for p in plans if p["ref"] == ref), None)
        if plan is not None:
            limit = _as_int(plan.get("resumeLimit"), 0)
            left = _as_int(plan.get("resumesLeft"), 0) + 1
            plan["resumesLeft"] = min(limit, left) if limit > 0 else left
            user["subscription"] = _arrange_plans(plans, now)
    return user


def _is_stale(operation: Any, now: int) -> bool:
    """Still "processing" long after any analysis could be: the server died mid-way."""
    return (
        isinstance(operation, dict)
        and operation.get("status") == "processing"
        and now - _as_int(operation.get("started_at"), 0) >= config.OPERATION_LEASE_SECONDS * 1000
    )


def _refund_stale_locked(user: dict[str, Any], now: int) -> dict[str, Any]:
    """Refund every abandoned operation once.  Caller holds the user transaction."""
    operations = _as_dict(user.get("operations"))
    for key, operation in operations.items():
        if _is_stale(operation, now):
            user = _refund_locked(user, operation, now)
            operations[key] = {
                **operation, "status": "reversed", "reversed_at": now, "updated_at": now, "reason": "interrupted",
            }
            user["operations"] = operations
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
        now = _now_ms()
        user = _as_dict(self.db.get(_user_path(uid)))
        if any(_is_stale(op, now) for op in _as_dict(user.get("operations")).values()):
            # A crash or restart left a charge behind: give it back.
            user = _as_dict(self.db.transaction(
                _user_path(uid), lambda current: _refund_stale_locked(_as_dict(current), now)
            ))
        subscription = _arrange_plans(_load_plans(user.get("subscription")), now)
        price_until = founding_price_until(_as_dict(user.get("founding")).get("since"))
        return {
            "credits": _as_int(user.get("credits"), 0),
            "subscription": subscription,
            "subscription_active": subscription_is_active(subscription),
            # Set while this founding member can still pay the founding price.
            "founding_price_until": price_until if price_until and price_until >= now else None,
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
        outcome: dict[str, Any] = {}

        def mutate(current: Any) -> Any:
            # Abandoned operations are refunded first, so this one can use that credit.
            user = _refund_stale_locked(_as_dict(current), now)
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
                    outcome.update(status="in_flight", source=existing.get("source", "none"),
                                   charged=_as_int(existing.get("charged"), 0))
                    return user
                elif status in {"reversed", "rejected"}:
                    # A retry after a refund is a new charge.
                    pass

            plan_ref = None
            subscription = _arrange_plans(_load_plans(user.get("subscription")), now)
            if subscription is not None and _plan_usable(subscription, now):
                plan_ref = subscription["ref"]
                subscription["resumesLeft"] = _as_int(subscription.get("resumesLeft"), 0) - 1
                # Re-arrange so the next plan is shown once this one is used up.
                user["subscription"] = _arrange_plans(_load_plans(subscription), now)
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
            if plan_ref:
                operations[operation_id]["plan_ref"] = plan_ref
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
            user = _refund_locked(user, operation, now)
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
    # AI allowances
    #
    # Only the analysis is charged.  The steps after it are included in that
    # charge, so each one must name the paid analysis it belongs to, work on
    # the same documents, and stay within the limits below.
    # ------------------------------------------------------------------
    def use_follow_up(
        self, uid: str, operation_id: Optional[str], step: str, fingerprint: str
    ) -> None:
        """Count one follow-up AI step, or raise if it is not allowed.

        An attempt counts even if the model call then fails: failed calls cost
        money too, and the limits leave plenty of room for retries.
        """
        if not operation_id or not _OPERATION_ID_RE.match(operation_id):
            raise AnalysisRequired("Run an analysis first.")
        per_analysis = config.AI_STEP_LIMITS[step]

        def mutate(current: Any) -> Any:
            user = _as_dict(current)
            operations = _as_dict(user.get("operations"))
            operation = _as_dict(operations.get(operation_id))
            if operation.get("kind") != "analysis" or operation.get("status") != "completed":
                raise AnalysisRequired("Run an analysis first.")
            # Analyses made before fingerprints were stored have none to compare.
            paid_for = _as_dict(operation.get("metadata")).get("input")
            if paid_for and paid_for != fingerprint:
                raise AnalysisRequired("These documents do not match the analysis.")

            steps = _as_dict(operation.get("steps"))
            used = _as_int(steps.get(step), 0)
            if used >= per_analysis:
                raise UsageLimitReached(
                    "You have reached the limit for this step on this analysis. "
                    "Start a new analysis to continue."
                )
            self._count_daily(user, "follow_up", config.AI_DAILY_STEPS_PER_USER)
            steps[step] = used + 1
            operation["steps"] = steps
            operations[operation_id] = operation
            user["operations"] = operations
            return user

        self.db.transaction(_user_path(uid), mutate)

    def use_latex_repair(self, uid: str) -> None:
        """Count one AI repair of a PDF that failed to compile."""

        def mutate(current: Any) -> Any:
            user = _as_dict(current)
            self._count_daily(user, "latex_repair", config.AI_DAILY_REPAIRS_PER_USER)
            return user

        self.db.transaction(_user_path(uid), mutate)

    def use_public_roast(self) -> None:
        """Count one roast against the site-wide daily total."""
        today = self._today()

        def mutate(current: Any) -> Any:
            usage = _as_dict(current)
            count = _as_int(usage.get("count"), 0) if usage.get("day") == today else 0
            if count >= config.ROAST_DAILY_TOTAL:
                raise UsageLimitReached(
                    "Resume Roast has reached its limit for today. Please come back tomorrow."
                )
            return {"day": today, "count": count + 1}

        self.db.transaction("aiUsage/roast", mutate)

    def use_assistant(self, uid: str) -> None:
        """Count one assistant message against the user's and the site's day."""

        def count_user(current: Any) -> Any:
            user = _as_dict(current)
            self._count_daily(user, "assistant", config.ASSISTANT_DAILY_PER_USER)
            return user

        today = self._today()

        def count_site(current: Any) -> Any:
            usage = _as_dict(current)
            count = _as_int(usage.get("count"), 0) if usage.get("day") == today else 0
            if count >= config.ASSISTANT_DAILY_TOTAL:
                raise UsageLimitReached("Buddy is very busy today. Please come back tomorrow.")
            return {"day": today, "count": count + 1}

        self.db.transaction(_user_path(uid), count_user)
        self.db.transaction("aiUsage/assistant", count_site)

    def save_assistant_action(self, uid: str, action_id: str, action: dict[str, Any], keep: int) -> None:
        """Hold a proposed change until the user confirms it (newest ``keep`` only)."""
        now = _now_ms()

        def mutate(current: Any) -> Any:
            actions = {
                key: value for key, value in _as_dict(current).items()
                if _as_int(_as_dict(value).get("expires_at")) > now
            }
            actions[action_id] = action
            newest = sorted(actions, key=lambda key: _as_int(actions[key].get("expires_at")))[-keep:]
            return {key: actions[key] for key in newest}

        self.db.transaction(f"assistantActions/{uid}", mutate)

    def take_assistant_action(self, uid: str, action_id: str) -> Optional[dict[str, Any]]:
        """Remove and return a proposed change, so it can be used only once."""
        taken: dict[str, Any] = {}

        def mutate(current: Any) -> Any:
            taken.clear()
            actions = _as_dict(current)
            taken.update(_as_dict(actions.pop(action_id, None)))
            return actions

        self.db.transaction(f"assistantActions/{uid}", mutate)
        return taken if _as_int(taken.get("expires_at")) > _now_ms() else None

    def _count_daily(self, user: dict[str, Any], bucket: str, limit: int) -> None:
        """Add one to a per-user daily counter.  Caller holds the user transaction."""
        today = self._today()
        usage = _as_dict(user.get("aiUsage"))
        if usage.get("day") != today:
            usage = {"day": today}
        used = _as_int(usage.get(bucket), 0)
        if used >= limit:
            raise UsageLimitReached("You have reached today's AI limit. Please try again tomorrow.")
        usage[bucket] = used + 1
        user["aiUsage"] = usage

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
                plans = _load_plans(user.get("subscription"))
                existing = next(
                    (
                        p for p in plans
                        if p.get("planId") == plan_id and _as_int(p.get("expiresAt"), 0) > now
                    ),
                    None,
                )
                if existing is not None:
                    # Same plan again: extend it.
                    base = _as_int(existing.get("expiresAt"), now)
                    existing["expiresAt"] = base + duration_days * 86_400_000
                    existing["resumesLeft"] = (
                        _as_int(existing.get("resumesLeft"), 0) + resume_limit
                    )
                    existing["resumeLimit"] = (
                        _as_int(existing.get("resumeLimit"), 0) + resume_limit
                    )
                else:
                    # A different plan is added next to the ones already held.
                    plans.append({
                        "ref": order_id,
                        "planId": plan_id,
                        "purchasedAt": now,
                        "expiresAt": now + duration_days * 86_400_000,
                        "resumesLeft": resume_limit,
                        "resumeLimit": resume_limit,
                    })
                user["subscription"] = _arrange_plans(plans, now)
                outcome["granted"] = True
            else:  # pragma: no cover - catalog is validated
                raise BillingError("Unknown product kind.")

            if product.get("founding"):
                # Founding membership: permanent flag (Career Workspace free
                # forever) plus the date the 12-month price lock started.
                founding = _as_dict(user.get("founding"))
                founding.setdefault("since", now)
                founding["lastPlan"] = product.get("id")
                user["founding"] = founding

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

    # ------------------------------------------------------------------
    # Pre-launch waitlist
    # ------------------------------------------------------------------
    def join_waitlist(
        self,
        email: str,
        plan: str,
        name: str = "",
        monthly_resumes: Optional[int] = None,
        source: str = "",
    ) -> bool:
        """Add or update a waitlist entry keyed by email.

        Returns True when the email is new.  Re-joining keeps the original
        join time.  A founding plan set by a verified payment is never
        overwritten by a free signup.
        """
        now = _now_ms()
        created = {"new": False}

        def _update(current: Any) -> dict[str, Any]:
            entry = _as_dict(current)
            if not entry.get("joinedAt"):
                created["new"] = True
                entry["joinedAt"] = now
            entry["email"] = email
            if not entry.get("paid"):
                entry["plan"] = plan
            if name:
                entry["name"] = name
            if monthly_resumes is not None:
                entry["monthlyResumes"] = monthly_resumes
            if source:
                entry["source"] = source
            entry["updatedAt"] = now
            return entry

        self.db.transaction(f"waitlist/{email_key(email)}", _update)
        if created["new"]:
            self.bump_waitlist_stat("joined")
        return created["new"]

    def founding_since(self, uid: str) -> Optional[int]:
        """Timestamp (ms) of the user's first founding purchase, if any."""
        since = _as_dict(self.db.get(f"{_user_path(uid)}/founding")).get("since")
        return _as_int(since, 0) or None

    def mark_waitlist_paid(
        self, email: str, plan: str, uid: str, order_id: str, amount: Optional[int] = None
    ) -> None:
        """Record a founding payment on the buyer's waitlist entry."""
        now = _now_ms()
        outcome = {"new": False}

        def _update(current: Any) -> dict[str, Any]:
            entry = _as_dict(current)
            entry.setdefault("joinedAt", now)
            entry["email"] = email
            entry["plan"] = plan
            entry["paid"] = True
            entry["uid"] = uid
            orders = _as_dict(entry.get("orders"))
            outcome["new"] = order_id not in orders
            if outcome["new"]:
                orders[order_id] = {"paidAt": now, "plan": plan, "amount": _as_int(amount, 0)}
            entry["orders"] = orders
            entry["updatedAt"] = now
            return entry

        self.db.transaction(f"waitlist/{email_key(email)}", _update)
        if outcome["new"]:
            self.bump_waitlist_stat("paid", revenue=_as_int(amount, 0))

    def touch_waitlist(self, email: str, name: str = "", product_id: str = "") -> None:
        """Make sure an email is on the waitlist without changing its plan.

        With ``product_id`` it also records that this email started paying.
        """
        now = _now_ms()
        created = {"new": False}

        def _update(current: Any) -> dict[str, Any]:
            entry = _as_dict(current)
            if not entry.get("joinedAt"):
                created["new"] = True
                entry["joinedAt"] = now
                entry["plan"] = "undecided"
                entry["source"] = "founding-checkout"
            entry["email"] = email
            if name:
                entry["name"] = name
            if product_id:
                entry["checkoutPlan"] = product_id.removeprefix("founding_")
                entry["checkoutStartedAt"] = now
                entry["checkoutAttempts"] = _as_int(entry.get("checkoutAttempts"), 0) + 1
            entry["updatedAt"] = now
            return entry

        self.db.transaction(f"waitlist/{email_key(email)}", _update)
        if created["new"]:
            self.bump_waitlist_stat("joined")
        if product_id:
            self.bump_waitlist_stat("checkout_started")

    def record_guest_purchase(self, email: str, order_id: str, product: dict[str, Any]) -> bool:
        """Store a verified email-only founding payment until the buyer signs in.

        Idempotent per order.  Returns True the first time an order is recorded.
        """
        now = _now_ms()
        outcome = {"new": False}

        def _update(current: Any) -> dict[str, Any]:
            entry = _as_dict(current)
            pending = _as_dict(entry.get("pendingOrders"))
            if order_id not in pending:
                outcome["new"] = True
                pending[order_id] = {"product": product, "paidAt": now, "claimed": False}
            entry.setdefault("joinedAt", now)
            entry["email"] = email
            entry["plan"] = str(product.get("id", "")).removeprefix("founding_")
            entry["paid"] = True
            entry["pendingOrders"] = pending
            entry["updatedAt"] = now
            return entry

        self.db.transaction(f"waitlist/{email_key(email)}", _update)
        if outcome["new"]:
            self.bump_waitlist_stat("paid", revenue=_as_int(product.get("amount"), 0))
        return outcome["new"]

    def claim_guest_purchases(self, uid: str, email: str) -> int:
        """Grant every unclaimed email-only founding purchase to this account."""
        path = f"waitlist/{email_key(email)}"
        entry = _as_dict(self.db.get(path))
        pending = _as_dict(entry.get("pendingOrders"))
        claimed = 0
        for order_id, item in pending.items():
            item = _as_dict(item)
            if item.get("claimed"):
                continue
            product = _as_dict(item.get("product"))
            if not product:
                continue
            # apply_purchase is idempotent per order id, so a retry never double-grants.
            self.apply_purchase(uid, order_id, product)
            self.db.update(f"{path}/pendingOrders/{order_id}", {"claimed": True, "claimedBy": uid, "claimedAt": _now_ms()})
            claimed += 1
        if claimed:
            self.db.update(path, {"uid": uid, "updatedAt": _now_ms()})
        return claimed

    # Daily waitlist funnel counters live at waitlistStats/days/{YYYY-MM-DD}/{event};
    # unique visitors at waitlistStats/visitors/{day}/{anonymous visitor id}.
    def bump_waitlist_stat(self, event: str, revenue: int = 0) -> None:
        def _update(current: Any) -> dict[str, Any]:
            day = _as_dict(current)
            day[event] = _as_int(day.get(event), 0) + 1
            if revenue:
                day["revenue"] = _as_int(day.get("revenue"), 0) + int(revenue)
            return day

        try:
            self.db.transaction(f"waitlistStats/days/{self._today()}", _update)
        except Exception:
            logger.warning("Waitlist stat %s not recorded", event, exc_info=True)

    def record_waitlist_event(self, event: str, visitor_id: str = "") -> None:
        self.bump_waitlist_stat(event)
        if event == "view" and visitor_id:
            self.db.set(f"waitlistStats/visitors/{self._today()}/{visitor_id}", True)

    def get_waitlist_stats(self) -> dict[str, Any]:
        raw = _as_dict(self.db.get("waitlistStats"))
        return {
            "days": {k: _as_dict(v) for k, v in _as_dict(raw.get("days")).items()},
            "visitors": {k: list(_as_dict(v).keys()) for k, v in _as_dict(raw.get("visitors")).items()},
        }

    def founding_spots(self) -> dict[str, int]:
        """How many of the limited founding spots are taken (one per paying email)."""
        taken = sum(1 for e in self.list_waitlist() if e.get("paid"))
        limit = int(config.FOUNDING_SPOTS)
        return {"limit": limit, "taken": taken, "left": max(0, limit - taken)}

    def is_founding_buyer(self, email: str) -> bool:
        return bool(_as_dict(self.db.get(f"waitlist/{email_key(email)}")).get("paid"))

    def list_waitlist(self) -> list[dict[str, Any]]:
        entries = [_as_dict(v) for v in _as_dict(self.db.get("waitlist")).values()]
        return sorted(entries, key=lambda e: _as_int(e.get("joinedAt"), 0))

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
