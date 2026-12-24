"""Public waitlist: join, re-join, validation, admin listing."""


def test_join_waitlist_stores_entry_without_reserving_a_plan(client, db):
    res = client.post("/waitlist", json={"email": " Person@Gmail.com ", "plan": "pro", "monthly_resumes": 50})
    assert res.status_code == 200
    assert res.json() == {"ok": True, "already_joined": False}
    entry = db.get("waitlist/person@gmail,com")
    assert entry["email"] == "person@gmail.com"
    assert entry["plan"] == "undecided"  # unpaid signups never reserve a plan
    assert "paid" not in entry
    assert entry["monthlyResumes"] == 50
    assert entry["joinedAt"] > 0


def test_rejoin_keeps_join_time_and_never_overwrites_a_paid_plan(client, db):
    client.post("/waitlist", json={"email": "a@gmail.com"})
    first = db.get("waitlist/a@gmail,com")["joinedAt"]
    from app.services.store import AppStore
    AppStore(db).mark_waitlist_paid("a@gmail.com", "pro", "uid-1", "order_1")
    res = client.post("/waitlist", json={"email": "a@gmail.com", "plan": "lite"})
    assert res.json()["already_joined"] is True
    entry = db.get("waitlist/a@gmail,com")
    assert entry["joinedAt"] == first
    assert entry["plan"] == "pro" and entry["paid"] is True


def test_invalid_and_disposable_emails_rejected(client):
    assert client.post("/waitlist", json={"email": "not-an-email"}).status_code == 422
    assert client.post("/waitlist", json={"email": "x@mailinator.com"}).status_code == 422
    assert client.post("/waitlist", json={"email": "a@gmail.com", "plan": "free-forever"}).status_code == 422


def test_admin_waitlist_requires_admin(client, auth_as):
    client.post("/waitlist", json={"email": "a@gmail.com"})
    client.post("/waitlist", json={"email": "b@gmail.com"})
    auth_as(admin=False)
    assert client.get("/admin/waitlist").status_code == 403
    auth_as(admin=True)
    body = client.get("/admin/waitlist").json()
    assert body["total"] == 2
    assert body["by_plan"] == {"undecided": 2}
    assert [e["email"] for e in body["entries"]] == ["a@gmail.com", "b@gmail.com"]


# ---------------------------------------------------------------------------
# Founding plan payments
# ---------------------------------------------------------------------------
from app import config  # noqa: E402
from app.services import payments  # noqa: E402
from app.services.payment_catalog import get_product  # noqa: E402
from tests.conftest import seed_user  # noqa: E402
from tests.test_payments import gateway_order, sign, store_order  # noqa: E402


def test_founding_prices_are_server_owned():
    assert get_product("founding_starter").amount == 12_900
    assert get_product("founding_lite").amount == 15_000
    assert get_product("founding_pro").amount == 49_900
    assert get_product("founding_year").amount == 549_900
    assert get_product("founding_year").duration_days == 365


def _fake_order(monkeypatch):
    monkeypatch.setattr(
        payments, "create_order",
        lambda product, receipt, uid: {"id": "order_f", "amount": product.amount, "currency": "INR", "receipt": receipt},
    )


def test_founding_sales_open_before_launch(client, auth_as, monkeypatch):
    auth_as("user-1")
    _fake_order(monkeypatch)
    monkeypatch.setattr(config, "FOUNDING_SALES_OPEN", True)
    res = client.post("/payment/create-order", json={"product_id": "founding_pro"})
    assert res.status_code == 200, res.text
    assert res.json()["amount"] == 49_900


def test_founding_closed_after_launch_except_member_renewals(client, auth_as, db, monkeypatch):
    import time

    _fake_order(monkeypatch)
    monkeypatch.setattr(config, "FOUNDING_SALES_OPEN", False)
    auth_as("new-user")
    assert client.post("/payment/create-order", json={"product_id": "founding_pro"}).status_code == 403
    # Regular plans are unaffected.
    assert client.post("/payment/create-order", json={"product_id": "plan_monthly"}).status_code == 200

    seed_user("member", founding={"since": int(time.time() * 1000) - 10 * 86_400_000})
    auth_as("member")
    assert client.post("/payment/create-order", json={"product_id": "founding_pro"}).status_code == 200

    seed_user("old-member", founding={"since": int(time.time() * 1000) - 400 * 86_400_000})
    auth_as("old-member")
    assert client.post("/payment/create-order", json={"product_id": "founding_pro"}).status_code == 403


def test_billing_state_says_until_when_a_member_can_renew(client, auth_as):
    import time

    now, day = int(time.time() * 1000), 86_400_000
    seed_user("member", founding={"since": now - 10 * day})
    seed_user("old-member", founding={"since": now - 400 * day})
    seed_user("other")
    until = {}
    for uid in ("member", "old-member", "other"):
        auth_as(uid)
        until[uid] = client.get("/billing/state").json()["founding_price_until"]
    assert until == {"member": now - 10 * day + config.FOUNDING_RENEWAL_DAYS * day, "old-member": None, "other": None}


def test_founding_payment_grants_plan_membership_and_marks_waitlist(client, auth_as, db, monkeypatch):
    auth_as("user-1", email="Buyer@Gmail.com")
    seed_user("user-1", credits=0)
    product = store_order(db, product_id="founding_pro")
    monkeypatch.setattr(payments, "fetch_order", lambda _oid: gateway_order("order_1", product.amount))
    res = client.post("/payment/verify-payment", json={
        "razorpay_order_id": "order_1",
        "razorpay_payment_id": "pay_1",
        "razorpay_signature": sign("order_1", "pay_1"),
    })
    assert res.status_code == 200, res.text
    assert res.json()["subscription"]["planId"] == "founding_pro"
    assert res.json()["subscription"]["resumesLeft"] == 50
    user = db.get("users/user-1")
    assert user["founding"]["since"] > 0
    entry = db.get("waitlist/buyer@gmail,com")
    assert entry["paid"] is True and entry["plan"] == "pro" and entry["uid"] == "user-1"


# ---------------------------------------------------------------------------
# Email-first founding checkout
# ---------------------------------------------------------------------------
def _guest_checkout(client, monkeypatch, email="buyer@gmail.com", product_id="founding_pro"):
    monkeypatch.setattr(
        payments, "create_order",
        lambda product, receipt, uid: {"id": "order_g", "amount": product.amount, "currency": "INR"},
    )
    return client.post("/waitlist/checkout", json={"email": email, "product_id": product_id})


def _verify(client, monkeypatch, amount=49_900):
    monkeypatch.setattr(payments, "fetch_order", lambda _oid: gateway_order("order_g", amount))
    return client.post("/waitlist/verify", json={
        "razorpay_order_id": "order_g",
        "razorpay_payment_id": "pay_g",
        "razorpay_signature": sign("order_g", "pay_g"),
    })


def test_guest_checkout_needs_no_login_and_does_not_reserve_until_paid(client, db, monkeypatch):
    res = _guest_checkout(client, monkeypatch)
    assert res.status_code == 200, res.text
    assert res.json()["amount"] == 49_900
    entry = db.get("waitlist/buyer@gmail,com")
    assert entry["plan"] == "undecided" and not entry.get("paid")


def test_guest_checkout_rejects_bad_input(client, monkeypatch):
    assert _guest_checkout(client, monkeypatch, email="nope").status_code == 422
    assert _guest_checkout(client, monkeypatch, email="x@mailinator.com").status_code == 422
    assert _guest_checkout(client, monkeypatch, product_id="plan_monthly").status_code == 400
    monkeypatch.setattr(config, "FOUNDING_SALES_OPEN", False)
    assert _guest_checkout(client, monkeypatch).status_code == 403


def test_guest_verify_records_purchase_and_bad_signature_fails(client, db, monkeypatch):
    _guest_checkout(client, monkeypatch)
    monkeypatch.setattr(payments, "fetch_order", lambda _oid: gateway_order("order_g", 49_900))
    bad = client.post("/waitlist/verify", json={
        "razorpay_order_id": "order_g", "razorpay_payment_id": "pay_g", "razorpay_signature": "forged",
    })
    assert bad.status_code == 400
    assert not db.get("waitlist/buyer@gmail,com").get("paid")

    ok = _verify(client, monkeypatch)
    assert ok.status_code == 200, ok.text
    assert ok.json() == {"verified": True, "product_id": "founding_pro", "email": "buyer@gmail.com"}
    entry = db.get("waitlist/buyer@gmail,com")
    assert entry["paid"] is True and entry["plan"] == "pro"
    assert entry["pendingOrders"]["order_g"]["claimed"] is False


def test_claim_grants_plan_once_to_verified_matching_email(client, db, auth_as, monkeypatch):
    _guest_checkout(client, monkeypatch)
    _verify(client, monkeypatch)

    auth_as("someone-else", email="other@gmail.com")
    assert client.post("/waitlist/claim").json() == {"claimed": 0}

    auth_as("unverified", email="buyer@gmail.com", email_verified=False)
    assert client.post("/waitlist/claim").json() == {"claimed": 0}

    auth_as("buyer", email="Buyer@Gmail.com")
    assert client.post("/waitlist/claim").json() == {"claimed": 1}
    assert client.post("/waitlist/claim").json() == {"claimed": 0}
    user = db.get("users/buyer")
    assert user["subscription"]["planId"] == "founding_pro"
    assert user["subscription"]["resumesLeft"] == 50
    assert user["founding"]["since"] > 0


def test_admin_waitlist_summary_counts_funnel_and_revenue(client, db, auth_as, monkeypatch):
    from app.services.store import AppStore
    store = AppStore(db)
    # Two anonymous visitors (one twice), a click and a failed payment.
    for vid in ("visitor-aaaa", "visitor-aaaa", "visitor-bbbb"):
        assert client.post("/waitlist/track", json={"event": "view", "visitor_id": vid}).json() == {"ok": True}
    client.post("/waitlist/track", json={"event": "plan_click"})
    client.post("/waitlist/track", json={"event": "payment_failed"})
    assert client.post("/waitlist/track", json={"event": "hack"}).status_code == 422
    assert client.post("/waitlist/track", json={"event": "view", "visitor_id": "bad/id"}).status_code == 422

    client.post("/waitlist", json={"email": "free@gmail.com"})
    store.touch_waitlist("left@gmail.com", "", "founding_pro")           # started paying, never finished
    store.touch_waitlist("guest@gmail.com", "", "founding_lite")
    store.record_guest_purchase("guest@gmail.com", "order_g", get_product("founding_lite").as_dict())
    store.record_guest_purchase("guest@gmail.com", "order_g", get_product("founding_lite").as_dict())  # repeat
    store.mark_waitlist_paid("member@gmail.com", "pro", "uid-9", "order_m", 49_900)

    auth_as(admin=True)
    body = client.get("/admin/waitlist").json()
    s = body["summary"]
    assert s["page_views"] == 3 and s["unique_visitors"] == 2
    assert s["joined"] == 4 and s["plan_clicks"] == 1 and s["payment_failed"] == 1
    assert s["checkout_started"] == 2
    assert s["payments"] == 2 and s["buyers"] == 2
    assert s["revenue"] == 15_000 + 49_900
    assert s["unclaimed"] == 1 and s["abandoned"] == 1
    assert body["paid_by_plan"] == {"lite": {"count": 1, "revenue": 15_000}, "pro": {"count": 1, "revenue": 49_900}}
    status_of = {e["email"]: e["status"] for e in body["entries"]}
    assert status_of == {
        "free@gmail.com": "joined",
        "left@gmail.com": "checkout_abandoned",
        "guest@gmail.com": "paid_unclaimed",
        "member@gmail.com": "paid",
    }
    today = body["daily"][0]
    assert today["view"] == 3 and today["visitors"] == 2 and today["paid"] == 2 and today["revenue"] == 64_900
    assert len(body["daily"]) == 30


def test_founding_spots_are_limited_to_the_first_buyers(client, db, auth_as, monkeypatch):
    from app.services.store import AppStore
    store = AppStore(db)
    monkeypatch.setattr(config, "FOUNDING_SPOTS", 2)
    assert client.get("/waitlist/spots").json() == {"limit": 2, "taken": 0, "left": 2, "open": True}

    store.mark_waitlist_paid("one@gmail.com", "pro", "uid-1", "order_1", 49_900)
    store.record_guest_purchase("two@gmail.com", "order_2", get_product("founding_lite").as_dict())
    store.join_waitlist("free@gmail.com", "undecided")  # free signups don't use a spot
    assert client.get("/waitlist/spots").json() == {"limit": 2, "taken": 2, "left": 0, "open": False}

    # Sold out: newcomers are refused on both checkout paths...
    res = _guest_checkout(client, monkeypatch, email="new@gmail.com")
    assert res.status_code == 409 and "founding spots are taken" in res.json()["detail"]
    auth_as("user-new", email="new@gmail.com")
    assert client.post("/payment/create-order", json={"product_id": "founding_pro"}).status_code == 409
    # ...but existing founding members can still buy again.
    assert _guest_checkout(client, monkeypatch, email="two@gmail.com").status_code == 200
