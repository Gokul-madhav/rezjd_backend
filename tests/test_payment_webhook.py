"""Razorpay webhook: purchases arrive even if the buyer's browser never reports back."""
from __future__ import annotations

import hashlib
import hmac
import json

import pytest

from app import config
from app.services import payments
from app.services.store import AppStore
from tests.conftest import seed_user
from tests.test_payments import gateway_order, sign, store_order


def send(client, order_id="order_1", amount=2_000, event="payment.captured", secret=None, **payment):
    body = json.dumps({"event": event, "payload": {"payment": {"entity": {
        "id": "pay_1", "order_id": order_id, "amount": amount, "currency": "INR",
        "status": "captured", **payment,
    }}}}).encode()
    signature = hmac.new(
        (secret or config.RAZORPAY_WEBHOOK_SECRET).encode(), body, hashlib.sha256
    ).hexdigest()
    return client.post("/payment/webhook", content=body, headers={
        "X-Razorpay-Signature": signature, "Content-Type": "application/json",
    })


def browser_verify(client, monkeypatch, amount=2_000):
    monkeypatch.setattr(payments, "fetch_order", lambda _oid: gateway_order("order_1", amount))
    return client.post("/payment/verify-payment", json={
        "razorpay_order_id": "order_1", "razorpay_payment_id": "pay_1",
        "razorpay_signature": sign("order_1", "pay_1"),
    })


def test_closed_tab_purchase_is_delivered_once(client, db):
    seed_user("user-1", credits=0)
    store_order(db)
    assert send(client).json() == {"status": "ok"}
    assert send(client).status_code == 200
    assert send(client, event="order.paid").status_code == 200
    assert db.get("users/user-1")["credits"] == 1
    assert db.get("payments/orders/order_1")["status"] == "paid"
    assert db.get("payments/orders/order_1")["payment_id"] == "pay_1"


@pytest.mark.parametrize("webhook_first", [True, False])
def test_webhook_and_browser_together_grant_once(client, auth_as, db, monkeypatch, webhook_first):
    auth_as("user-1")
    seed_user("user-1", credits=0)
    store_order(db)
    if webhook_first:
        send(client)
    response = browser_verify(client, monkeypatch)
    if not webhook_first:
        send(client)
    assert response.status_code == 200
    assert response.json()["verified"] is True and response.json()["credits"] == 1
    assert db.get("users/user-1")["credits"] == 1


def test_forged_or_tampered_webhook_is_rejected(client, db):
    seed_user("user-1", credits=0)
    store_order(db)
    # The API key secret must not work as the webhook secret either.
    assert send(client, secret="wrong").status_code == 400
    assert send(client, secret=config.RAZORPAY_KEY_SECRET).status_code == 400
    assert client.post("/payment/webhook", json={"event": "payment.captured"}).status_code == 400
    assert client.post("/payment/webhook", content=b"{}", headers={
        "X-Razorpay-Signature": "\u00e9".encode("latin-1")}).status_code == 400
    assert db.get("users/user-1")["credits"] == 0


def test_missing_secret_fails_closed(client, db, monkeypatch):
    seed_user("user-1", credits=0)
    store_order(db)
    monkeypatch.setattr(config, "RAZORPAY_WEBHOOK_SECRET", "")
    assert send(client, secret="x").status_code == 503
    assert db.get("users/user-1")["credits"] == 0


@pytest.mark.parametrize("override", [
    {"amount": 1}, {"currency": "USD"}, {"status": "failed"}, {"status": "authorized"},
    {"event": "payment.failed"}, {"order_id": "order_from_elsewhere"}, {"order_id": None},
])
def test_events_that_must_not_grant(client, db, override):
    seed_user("user-1", credits=0)
    store_order(db)
    response = send(client, **override)
    assert response.status_code == 200 and response.json() == {"status": "ignored"}
    assert db.get("users/user-1")["credits"] == 0


def test_signed_but_unreadable_event_is_400(client):
    body = b'{"event": "payment.captured"}'
    signature = hmac.new(config.RAZORPAY_WEBHOOK_SECRET.encode(), body, hashlib.sha256).hexdigest()
    assert client.post("/payment/webhook", content=body,
                       headers={"X-Razorpay-Signature": signature}).status_code == 400


def test_storage_failure_asks_razorpay_to_retry(client, db, monkeypatch):
    seed_user("user-1", credits=0)
    store_order(db)
    with monkeypatch.context() as broken:
        broken.setattr(AppStore, "apply_purchase", lambda *a: (_ for _ in ()).throw(RuntimeError("down")))
        assert send(client).status_code == 503
    assert send(client).status_code == 200
    assert db.get("users/user-1")["credits"] == 1


def test_founding_purchase_by_signed_in_user_takes_a_spot(client, auth_as, db, monkeypatch):
    auth_as("user-1", email="Buyer@Gmail.com")
    monkeypatch.setattr(payments, "create_order", lambda product, receipt, uid: {
        "id": "order_1", "amount": product.amount, "currency": "INR"})
    assert client.post("/payment/create-order", json={"product_id": "founding_pro"}).status_code == 200
    assert send(client, amount=49_900).json() == {"status": "ok"}
    assert db.get("users/user-1")["subscription"]["planId"] == "founding_pro"
    assert db.get("waitlist/buyer@gmail,com")["paid"] is True


def test_email_only_purchase_waits_for_sign_in_and_is_claimed_once(client, auth_as, db, monkeypatch):
    monkeypatch.setattr(payments, "create_order", lambda product, receipt, uid: {
        "id": "order_1", "amount": product.amount, "currency": "INR"})
    client.post("/waitlist/checkout", json={"email": "buyer@gmail.com", "product_id": "founding_pro"})
    assert send(client, amount=49_900).json() == {"status": "ok"}
    auth_as("buyer", email="buyer@gmail.com")
    assert client.post("/waitlist/claim").json() == {"claimed": 1}
    assert send(client, amount=49_900, event="order.paid").status_code == 200
    assert client.post("/waitlist/claim").json() == {"claimed": 0}
    assert db.get("users/buyer")["subscription"]["resumesLeft"] == 50
