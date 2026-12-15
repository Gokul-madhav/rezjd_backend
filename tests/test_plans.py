"""Holding several plans: buying one never removes or shortens another."""
from __future__ import annotations

import time

import pytest

from app.services import store as store_module
from app.services.db import MemoryDatabase
from app.services.payment_catalog import PRODUCTS
from app.services.store import AppStore, InsufficientBalance

DAY = 86_400_000


@pytest.fixture()
def store():
    return AppStore(MemoryDatabase())


def buy(store, order_id, product_id):
    return store.apply_purchase("u", order_id, PRODUCTS[product_id].as_dict())["subscription"]


def held(store):
    """{planId: resumesLeft}, current plan first."""
    sub = store.get_user_state("u")["subscription"]
    return {p["planId"]: p["resumesLeft"] for p in [sub, *sub.get("otherPlans", {}).values()]}


def jump(monkeypatch, days):
    later = int(time.time() * 1000) + days * DAY
    monkeypatch.setattr(store_module, "_now_ms", lambda: later)


@pytest.mark.parametrize("first,second", [
    ("founding_year", "plan_weekly"), ("plan_weekly", "founding_year"),
])
def test_both_plans_are_kept_and_the_soonest_to_expire_is_used_first(store, first, second):
    buy(store, "o1", first)
    buy(store, "o2", second)
    assert held(store) == {"weekly": 20, "founding_year": 600}
    assert list(held(store))[0] == "weekly"
    store.begin_operation("u", "op_00000001")
    assert held(store) == {"weekly": 19, "founding_year": 600}


def test_the_longer_plan_keeps_its_expiry_and_takes_over_after_the_short_one(store, monkeypatch):
    year_expiry = buy(store, "o1", "founding_year")["expiresAt"]
    buy(store, "o2", "plan_weekly")
    jump(monkeypatch, 8)
    state = store.get_user_state("u")
    assert state["subscription_active"] is True
    assert state["subscription"]["planId"] == "founding_year"
    assert state["subscription"]["expiresAt"] == year_expiry
    assert store.begin_operation("u", "op_00000001").source == "subscription"
    assert held(store) == {"founding_year": 599}


def test_next_plan_is_used_when_the_first_runs_out_then_credits(store):
    buy(store, "o1", "founding_lite")   # 15 resumes, 30 days
    buy(store, "o2", "plan_weekly")     # 20 resumes, 7 days
    for i in range(35):
        assert store.begin_operation("u", f"op_{i:08d}").source == "subscription"
    with pytest.raises(InsufficientBalance):
        store.begin_operation("u", "op_99999999")
    buy(store, "o3", "credit_single")
    assert store.begin_operation("u", "op_99999999").source == "credits"


def test_refund_goes_back_to_the_plan_that_was_charged(store):
    buy(store, "o1", "plan_monthly")
    store.begin_operation("u", "op_00000001")         # charged to monthly
    buy(store, "o2", "plan_weekly")                    # weekly is now in front
    store.begin_operation("u", "op_00000002")         # charged to weekly
    store.reverse_operation("u", "op_00000001")
    assert held(store) == {"weekly": 19, "monthly": 60}


def test_refund_of_the_last_resume_on_a_plan(store):
    buy(store, "o1", "plan_monthly")
    buy(store, "o2", "plan_weekly")
    for i in range(20):
        store.begin_operation("u", f"op_{i:08d}")
    assert held(store) == {"monthly": 60, "weekly": 0}
    store.reverse_operation("u", "op_00000019")
    assert held(store) == {"weekly": 1, "monthly": 60}


def test_buying_the_same_plan_again_extends_it_even_behind_another(store):
    buy(store, "o1", "plan_monthly")
    buy(store, "o2", "plan_weekly")
    buy(store, "o3", "plan_monthly")
    assert held(store) == {"weekly": 20, "monthly": 120}
    other = store.get_user_state("u")["subscription"]["otherPlans"]["o1"]
    assert other["resumeLimit"] == 120 and other["expiresAt"] > int(time.time() * 1000) + 59 * DAY


def test_replaying_a_payment_adds_nothing(store):
    buy(store, "o1", "founding_year")
    buy(store, "o2", "plan_weekly")
    buy(store, "o2", "plan_weekly")
    assert held(store) == {"weekly": 20, "founding_year": 600}


def test_plan_stored_before_this_change_is_kept(store):
    now = int(time.time() * 1000)
    store.db.set("users/u", {"subscription": {
        "planId": "founding_year", "purchasedAt": now, "expiresAt": now + 300 * DAY,
        "resumesLeft": 400, "resumeLimit": 600,
    }})
    buy(store, "o2", "plan_weekly")
    assert held(store) == {"weekly": 20, "founding_year": 400}


def test_expired_plans_are_dropped_on_the_next_purchase(store, monkeypatch):
    buy(store, "o1", "plan_weekly")
    jump(monkeypatch, 8)
    assert store.get_user_state("u")["subscription_active"] is False
    buy(store, "o2", "plan_monthly")
    assert held(store) == {"monthly": 60}
