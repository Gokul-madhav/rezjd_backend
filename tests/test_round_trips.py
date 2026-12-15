"""Each query is a trip to a database that may be far away: keep pages to a few."""
import sqlite3

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import QueuePool

from app.db import session as db_session
from tests.test_phase1 import career_client, career_engine  # noqa: F401


@pytest.mark.parametrize("path,limit", [
    ("/api/v1/dashboard", 4),
    ("/api/v1/jobs", 5),
    ("/api/v1/jobs/recommended", 7),
])
def test_pages_stay_within_a_few_queries(career_client, career_engine, path, limit):  # noqa: F811
    assert career_client.get(path).status_code == 200  # creates the account
    seen = []
    event.listen(career_engine, "before_cursor_execute", lambda *args: seen.append(args[2]))
    event.listen(career_engine, "commit", lambda conn: seen.append("COMMIT"))
    assert career_client.get(path).status_code == 200
    assert len(seen) <= limit, seen


def test_only_idle_connections_are_checked_and_dead_ones_replaced(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'x.db'}", poolclass=QueuePool, pool_size=1, max_overflow=0)
    db_session._ping_idle_connections(engine)
    clock, pings, alive = [1000.0], [], [True]
    monkeypatch.setattr(db_session.time, "monotonic", lambda: clock[0])

    def ping(connection):
        pings.append(connection)
        if not alive[0]:
            raise sqlite3.OperationalError("server closed the connection")
        return True

    monkeypatch.setattr(engine.dialect, "do_ping", ping)

    def use():
        with engine.connect() as connection:
            connection.execute(text("select 1"))
            return connection.connection.dbapi_connection

    first = use()
    assert use() is first and not pings
    clock[0] += 60
    assert use() is first and len(pings) == 1
    clock[0] += 60
    alive[0] = False
    assert use() is not first and len(pings) == 2
    engine.dispose()
