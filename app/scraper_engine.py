"""RezJd scraper engine: collects jobs in its own process, apart from the API.

    python -m app.scraper_engine

Run one per database, on any machine that can reach it. It shares nothing with
the API except the database (and R2): "Scrape now", pause, stop and schedule
changes in the admin panel all reach it through there. If a second engine is
started it waits idle and takes over when the first one stops.
"""
from __future__ import annotations

import logging
import os
import signal
import sys
import threading

from app import config
from app.db.session import check_database
from app.logging_config import configure_logging
from app.services import scheduler

logger = logging.getLogger("scraper_engine")


def main() -> int:
    configure_logging()
    # A poll that finds the previous scrape still running is normal, not news.
    logging.getLogger("apscheduler").setLevel(logging.ERROR)
    if not config.DATABASE_URL:
        logger.error("DATABASE_URL is not set; the scraper engine has nothing to work on.")
        return 1
    if check_database()["status"] != "ok":
        logger.error("Cannot reach the database in DATABASE_URL.")
        return 1

    stopping = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):  # SIGBREAK: Windows only
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stopping.set())

    scheduler.start()
    while not stopping.wait(1.0):  # short waits so Ctrl+C works on Windows
        pass
    logger.info("Scraper engine stopping")
    scheduler.stop()
    logging.shutdown()
    # A scrape may still be mid-request in a worker thread, and a normal exit
    # would wait for it. Everything it saved is already committed.
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
