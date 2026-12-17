"""Runs the scraper engine beside the API, for hosts with room for one service.

Off unless ``RUN_SCRAPER_ENGINE=true``. The engine stays its own process
(``python -m app.scraper_engine``); this only starts it, starts it again if it
dies, and stops it with the API. Once an engine runs on another machine, turn
the setting off here. Until then two are harmless: the database lease lets only
one of them collect.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading

from app import config
from app.environment import ROOT

logger = logging.getLogger(__name__)

COMMAND = [sys.executable, "-m", "app.scraper_engine"]
FIRST_RETRY_SECONDS = 10
LONGEST_RETRY_SECONDS = 300
STOP_SECONDS = 10


class EngineProcess:
    def __init__(self) -> None:
        self._stopping = threading.Event()
        self._process: subprocess.Popen | None = None
        self._thread = threading.Thread(target=self._supervise, name="scraper-engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """End the engine, letting it hand over its lease first."""
        self._stopping.set()
        self._thread.join(timeout=STOP_SECONDS + 5)

    def _spawn(self) -> subprocess.Popen:
        # A small connection pool: the API needs most of the database's slots.
        env = {**os.environ, "DATABASE_POOL_SIZE": "2", "DATABASE_MAX_OVERFLOW": "3"}
        process = subprocess.Popen(COMMAND, cwd=ROOT, env=env)
        if hasattr(os, "setpriority"):
            try:  # people using the site come before scraping
                os.setpriority(os.PRIO_PROCESS, process.pid, 10)
            except OSError:
                pass
        return process

    def _supervise(self) -> None:
        delay = FIRST_RETRY_SECONDS
        while not self._stopping.is_set():
            waited = 0.0
            try:
                self._process = self._spawn()
                logger.info("Scraper engine started beside the API (pid %s)", self._process.pid)
                while self._process.poll() is None and not self._stopping.wait(1.0):
                    waited += 1.0
            except OSError:
                logger.exception("Could not start the scraper engine")
            if self._stopping.is_set():
                break
            # One that ran for a while gets a quick restart; one that keeps failing does not.
            delay = FIRST_RETRY_SECONDS if waited >= LONGEST_RETRY_SECONDS else delay
            code = self._process.returncode if self._process else None
            logger.error("Scraper engine stopped (exit code %s); starting it again in %ss", code, delay)
            self._stopping.wait(delay)
            delay = min(delay * 2, LONGEST_RETRY_SECONDS)
        self._end()

    def _end(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_if_enabled() -> EngineProcess | None:
    if not config.RUN_SCRAPER_ENGINE:
        return None
    engine = EngineProcess()
    engine.start()
    return engine
