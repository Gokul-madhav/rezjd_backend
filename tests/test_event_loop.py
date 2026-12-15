"""The API runs as one process, so slow work on the event loop freezes the site
for everyone. Storage and file parsing must run in worker threads."""
import asyncio

import pytest

from app.routers import upload
from app.services.store import AppStore
from tests.conftest import seed_user
from tests.sample_docs import JD, RESUME


def _assert_off_loop():
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise AssertionError("blocking call on the event loop")


@pytest.fixture()
def guarded(monkeypatch):
    """Make the blocking functions fail when they run on the event loop."""
    seen = []

    def guard(owner, name):
        real = getattr(owner, name)

        def wrapper(*args, **kwargs):
            _assert_off_loop()
            seen.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    for name in ("begin_operation", "complete_operation", "reverse_operation", "get_user_state",
                 "get_order", "save_order", "founding_spots", "record_visit"):
        guard(AppStore, name)
    for name in ("extract_text", "extract_links", "validate_upload_content"):
        guard(upload, name)
    return seen


def test_uploads_and_storage_do_not_block_the_server(client, db, auth_as, guarded):
    auth_as()
    seed_user("user-1", credits=1)
    assert client.post("/upload/resume", files={"file": ("cv.txt", b"Jane Doe, engineer")}).status_code == 200
    assert client.get("/billing/state").status_code == 200
    assert client.get("/waitlist/spots").status_code == 200
    assert client.post("/telemetry/visit", json={"path": "/"}).status_code == 200
    client.post("/analyze/", json={"resume_text": RESUME, "jd_text": JD, "operation_id": "op-loop-1"})
    order = {"razorpay_order_id": "order_unknown1", "razorpay_payment_id": "pay_unknown1", "razorpay_signature": "0" * 64}
    assert client.post("/payment/verify-payment", json=order).status_code == 404
    assert {"extract_text", "extract_links", "validate_upload_content", "get_user_state",
            "founding_spots", "record_visit", "begin_operation", "reverse_operation", "get_order"} <= set(guarded)
