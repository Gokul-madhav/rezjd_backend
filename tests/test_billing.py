"""Credit integrity: atomic billing, idempotency, refunds and free credit."""
from __future__ import annotations

import time

import pytest

from app import config
from app.services.db import MemoryDatabase
from app.services.store import (
    AppStore,
    InsufficientBalance,
    OperationInFlight,
    subscription_is_active,
)
from app.models import AnalyzeResponse
from tests.conftest import seed_user
from tests.sample_docs import JD, RESUME


def make_store() -> AppStore:
    return AppStore(MemoryDatabase())


def analyze_result() -> AnalyzeResponse:
    return AnalyzeResponse(
        ats_score=70,
        match_score=65,
        gaps=["gap"],
        resume_summary="summary",
        jd_summary="jd summary",
    )


# ---------------------------------------------------------------------------
# Store semantics
# ---------------------------------------------------------------------------
def test_begin_operation_deducts_exactly_one_credit():
    store = make_store()
    store.db.set("users/u1", {"credits": 2})

    result = store.begin_operation("u1", "op_billing_0001")
    assert result.status == "started"
    assert result.source == "credits"
    assert result.charged == 1
    assert store.get_user_state("u1")["credits"] == 1


def test_begin_operation_twice_is_in_flight():
    store = make_store()
    store.db.set("users/u1", {"credits": 2})
    store.begin_operation("u1", "op_billing_0002")

    with pytest.raises(OperationInFlight):
        store.begin_operation("u1", "op_billing_0002")
    assert store.get_user_state("u1")["credits"] == 1


def test_completed_operation_replays_cached_result_without_charging():
    store = make_store()
    store.db.set("users/u1", {"credits": 2})
    store.begin_operation("u1", "op_billing_0003")
    store.complete_operation("u1", "op_billing_0003", {"ats_score": 80})

    replay = store.begin_operation("u1", "op_billing_0003")
    assert replay.status == "completed"
    assert replay.result == {"ats_score": 80}
    assert store.get_user_state("u1")["credits"] == 1


def test_reverse_operation_refunds_exactly_once():
    store = make_store()
    store.db.set("users/u1", {"credits": 2})
    store.begin_operation("u1", "op_billing_0004")

    store.reverse_operation("u1", "op_billing_0004", "provider_error")
    store.reverse_operation("u1", "op_billing_0004", "provider_error")

    assert store.get_user_state("u1")["credits"] == 2
    operations = store.db.get("users/u1/operations")
    assert operations["op_billing_0004"]["status"] == "reversed"


def test_stale_operation_lease_refunds_then_recharges():
    store = make_store()
    store.db.set("users/u1", {"credits": 2})
    store.begin_operation("u1", "op_billing_0005")

    stale_start = int(time.time() * 1000) - (config.OPERATION_LEASE_SECONDS + 5) * 1000
    store.db.update(
        "users/u1/operations/op_billing_0005",
        {"started_at": stale_start, "updated_at": stale_start},
    )

    result = store.begin_operation("u1", "op_billing_0005")
    assert result.status == "started"
    assert result.charged == 1
    # One charge total: refunded once, then re-charged once.
    assert store.get_user_state("u1")["credits"] == 1
    assert store.db.get("users/u1/operations/op_billing_0005/attempts") == 2


def test_insufficient_credits_does_not_mutate_balance():
    store = make_store()
    store.db.set("users/u1", {"credits": 0})

    with pytest.raises(InsufficientBalance):
        store.begin_operation("u1", "op_billing_0006")

    user = store.db.get("users/u1")
    assert user["credits"] == 0
    assert not user.get("operations")


def test_subscription_consumption_and_refund():
    now = int(time.time() * 1000)
    store = make_store()
    store.db.set(
        "users/u1",
        {
            "credits": 0,
            "subscription": {
                "planId": "weekly",
                "expiresAt": now + 86_400_000,
                "resumesLeft": 2,
                "resumeLimit": 20,
            },
        },
    )

    result = store.begin_operation("u1", "op_billing_0007")
    assert result.source == "subscription"
    assert result.charged == 0

    store.reverse_operation("u1", "op_billing_0007")
    subscription = store.get_user_state("u1")["subscription"]
    assert subscription["resumesLeft"] == 2


def test_subscription_never_refunds_above_its_limit():
    now = int(time.time() * 1000)
    store = make_store()
    store.db.set(
        "users/u1",
        {
            "subscription": {
                "planId": "weekly",
                "expiresAt": now + 86_400_000,
                "resumesLeft": 20,
                "resumeLimit": 20,
            }
        },
    )
    store.begin_operation("u1", "op_billing_0008")
    store.reverse_operation("u1", "op_billing_0008")
    assert store.get_user_state("u1")["subscription"]["resumesLeft"] == 20


def test_operation_history_is_bounded(monkeypatch):
    monkeypatch.setattr(config, "MAX_OPERATIONS_PER_USER", 10)
    store = make_store()
    store.db.set("users/u1", {"credits": 100})
    for index in range(15):
        operation_id = f"op_prune_{index:04d}"
        store.begin_operation("u1", operation_id)
        store.complete_operation("u1", operation_id, {"ats_score": index})

    operations = store.db.get("users/u1/operations")
    assert len(operations) == 10
    # The oldest finished records are dropped first.
    assert "op_prune_0000" not in operations
    assert "op_prune_0014" in operations


def test_subscription_is_active_requires_plan_expiry_and_uses():
    now = 1_000_000
    assert subscription_is_active({"planId": "weekly", "expiresAt": now + 1, "resumesLeft": 1}, now)
    assert not subscription_is_active({"planId": "weekly", "expiresAt": now - 1, "resumesLeft": 1}, now)
    assert not subscription_is_active({"planId": "weekly", "expiresAt": now + 1, "resumesLeft": 0}, now)
    assert not subscription_is_active(None, now)


def test_operation_id_is_validated():
    from app.services.store import InvalidOperationId

    store = make_store()
    store.db.set("users/u1", {"credits": 1})
    for bad in ("short", "bad id!", "x" * 65):
        with pytest.raises(InvalidOperationId):
            store.begin_operation("u1", bad)


# ---------------------------------------------------------------------------
# HTTP: billable analysis
# ---------------------------------------------------------------------------
def test_analyze_charges_once_and_replays(client, auth_as, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=5)
    calls = []

    def fake_analyze(*_args, **_kwargs):
        calls.append(1)
        return analyze_result()

    monkeypatch.setattr("app.routers.analyze.analyze_resume_jd", fake_analyze)

    payload = {
        "resume_text": RESUME,
        "jd_text": JD,
        "operation_id": "op_http_analyze_1",
    }
    first = client.post("/analyze/", json=payload)
    assert first.status_code == 200, first.text
    assert first.json()["ats_score"] == 70
    assert client.get("/billing/state").json()["credits"] == 4

    second = client.post("/analyze/", json=payload)
    assert second.status_code == 200
    assert second.json() == first.json()
    assert len(calls) == 1
    assert client.get("/billing/state").json()["credits"] == 4


def test_analyze_returns_402_without_credits(client, auth_as, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=0)
    called = []
    monkeypatch.setattr(
        "app.routers.analyze.analyze_resume_jd",
        lambda *a, **k: called.append(1) or analyze_result(),
    )

    response = client.post(
        "/analyze/",
        json={"resume_text": RESUME, "jd_text": JD, "operation_id": "op_http_nocreds_1"},
    )
    assert response.status_code == 402
    assert called == []


def test_analyze_refunds_on_provider_failure(client, auth_as, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=5)

    def fail(*_args, **_kwargs):
        raise RuntimeError("provider exploded with secret details")

    monkeypatch.setattr("app.routers.analyze.analyze_resume_jd", fail)

    response = client.post(
        "/analyze/",
        json={"resume_text": RESUME, "jd_text": JD, "operation_id": "op_http_refund_1"},
    )
    assert response.status_code == 502
    assert "secret" not in response.text.lower()
    assert client.get("/billing/state").json()["credits"] == 5


def test_analyze_duplicate_in_flight_returns_409(client, auth_as, monkeypatch):
    auth_as("user-1")
    seed_user("user-1", credits=2)
    monkeypatch.setattr(
        "app.routers.analyze.analyze_resume_jd", lambda *a, **k: analyze_result()
    )
    from app.services.store import get_store

    get_store().begin_operation("user-1", "op_http_dup_0001")

    response = client.post(
        "/analyze/",
        json={"resume_text": RESUME, "jd_text": JD, "operation_id": "op_http_dup_0001"},
    )
    assert response.status_code == 409
    assert client.get("/billing/state").json()["credits"] == 1


# ---------------------------------------------------------------------------
# HTTP: free credit
# ---------------------------------------------------------------------------
def test_free_credit_granted_once_per_email(client, auth_as):
    auth_as("user-1", email="first@example.com")
    seed_user("user-1", credits=0)

    first = client.post("/billing/claim-free-credit")
    assert first.status_code == 200
    assert first.json() == {
        "granted": True,
        "already_claimed": False,
        "credits": config.FREE_CREDIT_AMOUNT,
    }

    second = client.post("/billing/claim-free-credit")
    assert second.status_code == 200
    assert second.json()["granted"] is False
    assert second.json()["already_claimed"] is True
    assert second.json()["credits"] == config.FREE_CREDIT_AMOUNT


def test_free_credit_cannot_be_reclaimed_by_a_second_account(client, auth_as):
    auth_as("user-1", email="shared@example.com")
    seed_user("user-1", credits=0)
    assert client.post("/billing/claim-free-credit").json()["granted"] is True

    auth_as("user-2", email="shared@example.com")
    seed_user("user-2", credits=0)
    response = client.post("/billing/claim-free-credit")
    assert response.status_code == 200
    assert response.json()["granted"] is False
    assert response.json()["already_claimed"] is True
    assert response.json()["credits"] == 0


def test_free_credit_rejects_disposable_email(client, auth_as):
    auth_as("user-1", email="throwaway@mailinator.com")
    seed_user("user-1", credits=0)

    response = client.post("/billing/claim-free-credit")
    assert response.status_code == 403
    assert client.get("/billing/state").json()["credits"] == 0


def test_free_credit_rejects_disposable_subdomain(client, auth_as):
    auth_as("user-1", email="x@inbox.yopmail.com")
    seed_user("user-1", credits=0)
    assert client.post("/billing/claim-free-credit").status_code == 403


def test_free_credit_requires_email(client, auth_as):
    auth_as("user-1", email=None)
    seed_user("user-1", credits=0)
    assert client.post("/billing/claim-free-credit").status_code == 400


def test_free_credit_requires_verified_email(client, auth_as):
    auth_as("user-1", email="new@example.com", email_verified=False)
    seed_user("user-1", credits=0)
    response = client.post("/billing/claim-free-credit")
    assert response.status_code == 403
    assert client.get("/billing/state").json()["credits"] == 0


def test_billing_state_is_server_authoritative(client, auth_as):
    auth_as("user-1")
    seed_user(
        "user-1",
        credits=7,
        subscription={
            "planId": "weekly",
            "expiresAt": int(time.time() * 1000) + 86_400_000,
            "resumesLeft": 3,
            "resumeLimit": 20,
        },
    )
    state = client.get("/billing/state").json()
    assert state["credits"] == 7
    assert state["subscription_active"] is True


# ---------------------------------------------------------------------------
# Analyses cut off by a crash or restart
# ---------------------------------------------------------------------------
def _abandon(store, operation_id):
    old = int(time.time() * 1000) - (config.OPERATION_LEASE_SECONDS + 5) * 1000
    store.db.update(f"users/u1/operations/{operation_id}", {"started_at": old, "updated_at": old})


def test_crashed_analysis_is_refunded_once_when_the_balance_is_read():
    store = make_store()
    store.db.set("users/u1", {"credits": 1})
    store.begin_operation("u1", "op_crash_0001")
    assert store.get_user_state("u1")["credits"] == 0      # may still be running
    _abandon(store, "op_crash_0001")
    assert store.get_user_state("u1")["credits"] == 1
    assert store.get_user_state("u1")["credits"] == 1
    assert store.db.get("users/u1/operations/op_crash_0001/reason") == "interrupted"
    store.complete_operation("u1", "op_crash_0001", {})     # too late to count
    store.reverse_operation("u1", "op_crash_0001")
    assert store.get_user_state("u1")["credits"] == 1


def test_crashed_analysis_credit_pays_for_a_new_analysis():
    store = make_store()
    store.db.set("users/u1", {"credits": 1})
    store.begin_operation("u1", "op_crash_0002")
    _abandon(store, "op_crash_0002")
    assert store.begin_operation("u1", "op_crash_0003").source == "credits"
    assert store.db.get("users/u1/credits") == 0


def test_crashed_analysis_on_a_plan_gives_the_resume_back():
    store = make_store()
    now = int(time.time() * 1000)
    store.db.set("users/u1", {"subscription": {
        "planId": "weekly", "purchasedAt": now, "expiresAt": now + 86_400_000, "resumesLeft": 1, "resumeLimit": 20}})
    store.begin_operation("u1", "op_crash_0004")
    _abandon(store, "op_crash_0004")
    assert store.get_user_state("u1")["subscription"]["resumesLeft"] == 1


def test_analysis_stopped_by_a_shutdown_is_refunded_at_once(monkeypatch):
    import asyncio
    import threading

    from app.auth import AuthUser
    from app.models import AnalyzeRequest
    from app.routers import analyze as route

    store = make_store()
    store.db.set("users/u1", {"credits": 1})
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(route, "analyze_resume_jd", lambda *a: (started.set(), release.wait(5)))

    async def run():
        task = asyncio.create_task(route.analyze(
            AnalyzeRequest(resume_text=RESUME, jd_text=JD, operation_id="op_crash_0005"),
            AuthUser(uid="u1", email="a@example.com", admin=False, email_verified=True), store))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

    asyncio.run(run())
    assert store.db.get("users/u1/credits") == 1
