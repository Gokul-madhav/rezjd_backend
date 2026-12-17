"""RUN_SCRAPER_ENGINE: the API starts the scraper engine as a child process."""
from __future__ import annotations

import sys
import time

import pytest

from app import engine_process


def _until(check, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.05)
    return False


def test_off_by_default():
    assert engine_process.start_if_enabled() is None


def test_api_starts_and_stops_the_engine_when_asked(monkeypatch):
    from fastapi.testclient import TestClient
    from main import app

    monkeypatch.setattr("app.config.RUN_SCRAPER_ENGINE", True)
    monkeypatch.setattr(engine_process, "COMMAND", [sys.executable, "-c", "import time; time.sleep(60)"])
    started = []
    real = engine_process.EngineProcess._spawn
    monkeypatch.setattr(engine_process.EngineProcess, "_spawn",
                        lambda self: started.append(real(self)) or started[-1])
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert _until(lambda: started)
        assert started[0].poll() is None
    assert len(started) == 1 and started[0].poll() is not None  # gone with the API


def test_an_engine_that_dies_is_started_again(monkeypatch, tmp_path):
    marks = tmp_path / "starts"
    code = f"open({str(marks)!r}, 'a').write('x')"
    monkeypatch.setattr(engine_process, "COMMAND", [sys.executable, "-c", code])
    monkeypatch.setattr(engine_process, "FIRST_RETRY_SECONDS", 0.05)
    engine = engine_process.EngineProcess()
    engine.start()
    try:
        assert _until(lambda: marks.exists() and len(marks.read_text()) >= 2)
    finally:
        engine.stop()
    assert not engine._thread.is_alive()


def test_engine_gets_a_small_database_pool(monkeypatch):
    seen = {}

    def fake(command, cwd, env):
        seen.update(env)
        raise OSError("not really started")

    monkeypatch.setattr(engine_process.subprocess, "Popen", fake)
    with pytest.raises(OSError):
        engine_process.EngineProcess()._spawn()
    assert int(seen["DATABASE_POOL_SIZE"]) + int(seen["DATABASE_MAX_OVERFLOW"]) == 5
