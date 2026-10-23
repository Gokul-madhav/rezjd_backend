"""Razorpay order creation, signature verification and entitlements."""
from __future__ import annotations

import hashlib
import hmac
import time

import pytest

from app import config
from app.services import payments
from app.services.payment_catalog import (
    PRODUCTS,
    get_product,
    product_for_legacy_amount,
    resolve_product,
)
from tests.conftest import seed_user

SECRET = config.RAZORPAY_KEY_SECRET


def sign(order_id: str, payment_id: str, secret: str = SECRET) -> str:
    return hmac.new(
        secret.encode(), f"{order_id}|{payment_id}".encode(), hashlib.sha256
    ).hexdigest()


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
def test_catalog_prices_are_server_owned():
    assert get_product("credit_single").amount == 2_000
    assert get_product("credit_pack_10").amount == 18_000
    assert get_product("plan_weekly").amount == 30_000
    assert get_product("plan_monthly").amount == 75_000
    # The client cannot change the price of a product it names.
    assert resolve_product("credit_single", 1).amount == 2_000
    assert resolve_product(None, 199) is None


def test_legacy_amounts_map_uniquely_to_products():
    assert product_for_legacy_amount(2_000).id == "credit_single"
    assert product_for_legacy_amount(75_000).id == "plan_monthly"
    assert product_for_legacy_amount(123) is None
    assert resolve_product("nope", None) is None
    assert len({p.amount for p in PRODUCTS.values()}) == len(PRODUCTS)


# ---------------------------------------------------------------------------
# Signatures
# ---------------------------------------------------------------------------
def test_signature_verification_accepts_valid_hmac():
    payments.verify_signature("order_1", "pay_1", sign("order_1", "pay_1"))


def test_signature_verification_rejects_tampering():
    with pytest.raises(payments.SignatureMismatch):
        payments.verify_signature("order_1", "pay_1", sign("order_2", "pay_1"))


def test_signature_verification_rejects_wrong_secret():
    with pytest.raises(payments.SignatureMismatch):
        payments.verify_signature("order_1", "pay_1", sign("order_1", "pay_1", "other"))


def test_signature_verification_rejects_missing_fields():
    with pytest.raises(payments.SignatureMismatch):
        payments.verify_signature("", "pay_1", "sig")


# ---------------------------------------------------------------------------
# HTTP: create order
# ---------------------------------------------------------------------------
def test_create_order_uses_catalog_price(client, auth_as, monkeypatch):
    auth_as("user-1")
    captured = {}

    def fake_create(product, receipt, uid):
        captured.update(product=product, receipt=receipt, uid=uid)
        return {
            "id": "order_abc",
            "amount": product.amount,
            "currency": product.currency,
            "receipt": receipt,
        }

    monkeypatch.setattr(payments, "create_order", fake_create)

    response = client.post(
        "/payment/create-order",
        json={"product_id": "credit_single", "amount": 2_000},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["product_id"] == "credit_single"
    assert body["amount"] == 2_000
    assert body["key_id"] == config.RAZORPAY_KEY_ID
    assert captured["uid"] == "user-1"
    assert captured["product"].amount == 2_000


def test_create_order_rejects_unknown_product(client, auth_as):
    auth_as("user-1")
    assert client.post("/payment/create-order", json={"product_id": "free_money"}).status_code == 400
    assert client.post("/payment/create-order", json={"amount": 123}).status_code == 400


def test_create_order_rejects_currency_mismatch(client, auth_as):
    auth_as("user-1")
    response = client.post(
        "/payment/create-order", json={"product_id": "credit_single", "currency": "USD"}
    )
    assert response.status_code == 400


def test_create_order_returns_503_without_credentials(client, auth_as, monkeypatch):
    auth_as("user-1")
    monkeypatch.setattr(config, "RAZORPAY_KEY_ID", "")
    monkeypatch.setattr(config, "RAZORPAY_KEY_SECRET", "")
    response = client.post("/payment/create-order", json={"product_id": "credit_single"})
    assert response.status_code == 503
    assert "razorpay" not in response.text.lower()


# ---------------------------------------------------------------------------
# HTTP: verify payment
# ---------------------------------------------------------------------------
def store_order(db, order_id="order_1", uid="user-1", product_id="credit_single"):
    product = get_product(product_id)
    db.set(
        f"payments/orders/{order_id}",
        {
            "order_id": order_id,
            "uid": uid,
            "product_id": product.id,
            "product": product.as_dict(),
            "amount": product.amount,
            "currency": product.currency,
            "status": "created",
        },
    )
    return product


def gateway_order(order_id: str, amount: int, currency: str = "INR", status: str = "paid"):
    return {"id": order_id, "amount": amount, "currency": currency, "status": status}


def test_verify_payment_grants_credits_once(client, auth_as, db, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=0)
    product = store_order(db)
    monkeypatch.setattr(
        payments, "fetch_order", lambda _oid: gateway_order("order_1", product.amount)
    )

    payload = {
        "razorpay_order_id": "order_1",
        "razorpay_payment_id": "pay_1",
        "razorpay_signature": sign("order_1", "pay_1"),
    }
    first = client.post("/payment/verify-payment", json=payload)
    assert first.status_code == 200, first.text
    assert first.json()["verified"] is True
    assert first.json()["granted"] is True
    assert first.json()["credits"] == 1

    replay = client.post("/payment/verify-payment", json=payload)
    assert replay.status_code == 200
    assert replay.json()["granted"] is False
    assert replay.json()["credits"] == 1

    order = db.get("payments/orders/order_1")
    assert order["status"] == "paid"
    assert order["payment_id"] == "pay_1"


def test_verify_payment_activates_subscription(client, auth_as, db, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=0)
    product = store_order(db, product_id="plan_weekly")
    monkeypatch.setattr(
        payments, "fetch_order", lambda _oid: gateway_order("order_1", product.amount)
    )

    response = client.post(
        "/payment/verify-payment",
        json={
            "razorpay_order_id": "order_1",
            "razorpay_payment_id": "pay_1",
            "razorpay_signature": sign("order_1", "pay_1"),
        },
    )
    assert response.status_code == 200, response.text
    subscription = response.json()["subscription"]
    assert subscription["planId"] == "weekly"
    assert subscription["resumesLeft"] == product.resume_limit
    assert subscription["expiresAt"] > int(time.time() * 1000)


def test_verify_payment_rejects_bad_signature(client, auth_as, db, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=0)
    product = store_order(db)
    monkeypatch.setattr(
        payments, "fetch_order", lambda _oid: gateway_order("order_1", product.amount)
    )

    response = client.post(
        "/payment/verify-payment",
        json={
            "razorpay_order_id": "order_1",
            "razorpay_payment_id": "pay_1",
            "razorpay_signature": "0" * 64,
        },
    )
    assert response.status_code == 400
    assert client.get("/billing/state").json()["credits"] == 0


def test_verify_payment_rejects_other_users_order(client, auth_as, db):
    auth_as("user-2")
    store_order(db, uid="user-1")
    response = client.post(
        "/payment/verify-payment",
        json={
            "razorpay_order_id": "order_1",
            "razorpay_payment_id": "pay_1",
            "razorpay_signature": sign("order_1", "pay_1"),
        },
    )
    assert response.status_code == 404


def test_verify_payment_rejects_amount_mismatch(client, auth_as, db, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=0)
    store_order(db)
    monkeypatch.setattr(
        payments, "fetch_order", lambda _oid: gateway_order("order_1", 1)
    )
    response = client.post(
        "/payment/verify-payment",
        json={
            "razorpay_order_id": "order_1",
            "razorpay_payment_id": "pay_1",
            "razorpay_signature": sign("order_1", "pay_1"),
        },
    )
    assert response.status_code == 400
    assert client.get("/billing/state").json()["credits"] == 0


def test_verify_payment_rejects_failed_gateway_state(client, auth_as, db, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=0)
    product = store_order(db)
    monkeypatch.setattr(
        payments,
        "fetch_order",
        lambda _oid: gateway_order("order_1", product.amount, status="failed"),
    )
    response = client.post(
        "/payment/verify-payment",
        json={
            "razorpay_order_id": "order_1",
            "razorpay_payment_id": "pay_1",
            "razorpay_signature": sign("order_1", "pay_1"),
        },
    )
    assert response.status_code == 400


def test_verify_payment_unknown_order_is_404(client, auth_as):
    auth_as("user-1")
    response = client.post(
        "/payment/verify-payment",
        json={
            "razorpay_order_id": "order_missing",
            "razorpay_payment_id": "pay_1",
            "razorpay_signature": sign("order_missing", "pay_1"),
        },
    )
    assert response.status_code == 404


def test_verify_payment_rejects_currency_mismatch(client, auth_as, db, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=0)
    product = store_order(db)
    monkeypatch.setattr(
        payments,
        "fetch_order",
        lambda _oid: gateway_order("order_1", product.amount, currency="USD"),
    )
    response = client.post(
        "/payment/verify-payment",
        json={
            "razorpay_order_id": "order_1",
            "razorpay_payment_id": "pay_1",
            "razorpay_signature": sign("order_1", "pay_1"),
        },
    )
    assert response.status_code == 400
