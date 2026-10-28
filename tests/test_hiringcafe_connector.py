"""HiringCafe connector: URL-paste mode, domain safety, and unlimited paging."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from app.services.jobs.base_connector import ConnectorConfigError
from app.services.jobs.hiringcafe_connector import HiringCafeConnector

CONN = HiringCafeConnector()


def _fake_page_html(hits: list[dict], *, is_last: bool = False, total_count: int = 100) -> str:
    page_props = {
        "ssrHits": hits,
        "ssrPageSize": len(hits),
        "ssrTotalCount": total_count,
        "ssrIsLastPage": is_last,
    }
    next_data = {"props": {"pageProps": page_props}}
    links = "".join(f'<a href="/job/x-{h["requisition_id"]}">j</a>' for h in hits)
    return f'<html>{links}<script id="__NEXT_DATA__" type="application/json">{json.dumps(next_data)}</script></html>'


def _hit(req_id: str) -> dict:
    return {"requisition_id": req_id, "v5_processed_job_data": {}}


def _hit_dated(req_id: str, posted_iso: str) -> dict:
    return {"requisition_id": req_id, "v5_processed_job_data": {"estimated_publish_date": posted_iso}}


def _iso_minutes(minutes_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# validate_config: url mode
# ---------------------------------------------------------------------------

def test_url_mode_strips_page_param_and_defaults_to_unlimited():
    cfg = CONN.validate_config({
        "url": "https://hiringcafe.com/classic?searchState=%7B%22searchQuery%22%3A%22x%22%7D&page=3"
    })
    assert cfg["url"] == "https://hiringcafe.com/classic?searchState=%7B%22searchQuery%22%3A%22x%22%7D"
    assert cfg["days"] == 0  # all time, not the usual 7-day default
    assert cfg["max_pages"] == 0  # unlimited, not the usual connector default


def test_url_mode_respects_explicit_overrides():
    cfg = CONN.validate_config({
        "url": "https://hiringcafe.com/classic?searchState=%7B%7D", "days": 3, "max_pages": 5,
    })
    assert cfg["days"] == 3
    assert cfg["max_pages"] == 5


def test_url_mode_accepts_subdomain():
    cfg = CONN.validate_config({"url": "https://www.hiringcafe.com/classic"})
    assert cfg["url"] == "https://www.hiringcafe.com/classic"


@pytest.mark.parametrize("bad_url", [
    "https://evil.com/steal",
    "http://hiringcafe.com/classic",  # not https
    "https://notreallyhiringcafe.com/classic",  # suffix match, not a real subdomain
])
def test_url_mode_rejects_non_hiringcafe_links(bad_url):
    with pytest.raises(ConnectorConfigError):
        CONN.validate_config({"url": bad_url})


def test_endpoint_returns_pasted_url_directly():
    cfg = CONN.validate_config({"url": "https://hiringcafe.com/classic?searchState=%7B%7D"})
    assert CONN.endpoint(cfg) == "https://hiringcafe.com/classic?searchState=%7B%7D"


def test_non_url_mode_keeps_existing_defaults():
    cfg = CONN.validate_config({})
    assert cfg["days"] == 7
    assert cfg["max_pages"] == 10
    assert "url" not in cfg


# ---------------------------------------------------------------------------
# Sub-day recency windows (minutes)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("minutes,expected_days", [(30, 1), (60, 1), (120, 1), (360, 1), (1440, 1), (1441, 2)])
def test_minutes_requests_smallest_day_bucket_that_covers_the_window(minutes, expected_days):
    cfg = CONN.validate_config({"minutes": minutes})
    assert cfg["minutes"] == minutes
    assert cfg["days"] == expected_days  # HiringCafe's own bucket can't go below a day


def test_minutes_out_of_range_rejected():
    with pytest.raises(ConnectorConfigError):
        CONN.validate_config({"minutes": 0})
    with pytest.raises(ConnectorConfigError):
        CONN.validate_config({"minutes": 10081})


def test_explicit_days_not_overridden_by_minutes_bucket_guess():
    cfg = CONN.validate_config({"minutes": 30, "days": 3})
    assert cfg["minutes"] == 30
    assert cfg["days"] == 3  # admin's explicit choice wins over the auto-guessed bucket


def test_minutes_filters_locally_tighter_than_the_day_bucket(monkeypatch):
    hits = [_hit_dated("recent", _iso_minutes(10)), _hit_dated("stale_within_day", _iso_minutes(90))]
    html = _fake_page_html(hits, is_last=True)
    monkeypatch.setattr(HiringCafeConnector, "_get", lambda self, url, **kw: html)

    cfg = CONN.validate_config({"minutes": 30, "fetch_details": False})
    results, notes = CONN._fetch_jobs_with_notes(cfg)

    assert [r["requisition_id"] for r in results] == ["recent"]
    assert any("last 30 minute(s)" in n for n in notes)


# ---------------------------------------------------------------------------
# Unlimited paging (max_pages=0)
# ---------------------------------------------------------------------------

def test_max_pages_zero_scrapes_until_last_page(monkeypatch):
    pages = [
        _fake_page_html([_hit("r1"), _hit("r2")]),
        _fake_page_html([_hit("r3")]),
        _fake_page_html([_hit("r4")], is_last=True),
    ]
    calls = {"n": 0}

    def fake_get(self, url, *, json_response=False):
        html = pages[min(calls["n"], len(pages) - 1)]
        calls["n"] += 1
        return html

    monkeypatch.setattr(HiringCafeConnector, "_get", fake_get)
    cfg = CONN.validate_config({"max_pages": 0, "fetch_details": False})
    results, notes = CONN._fetch_jobs_with_notes(cfg)

    assert [r["requisition_id"] for r in results] == ["r1", "r2", "r3", "r4"]
    assert calls["n"] == 3  # stopped at the page marked ssrIsLastPage, not an arbitrary cap
    assert any("Scanned 3 page" in n for n in notes)


def test_max_pages_limit_still_respected_when_set(monkeypatch):
    pages = [
        _fake_page_html([_hit("r1")]),
        _fake_page_html([_hit("r2")]),
        _fake_page_html([_hit("r3")]),  # never reached - max_pages=2 stops first
    ]
    calls = {"n": 0}

    def fake_get(self, url, *, json_response=False):
        html = pages[calls["n"]]
        calls["n"] += 1
        return html

    monkeypatch.setattr(HiringCafeConnector, "_get", fake_get)
    cfg = CONN.validate_config({"max_pages": 2, "fetch_details": False})
    results, _ = CONN._fetch_jobs_with_notes(cfg)

    assert [r["requisition_id"] for r in results] == ["r1", "r2"]
    assert calls["n"] == 2


def test_on_progress_called_after_each_page_with_running_count(monkeypatch):
    pages = [
        _fake_page_html([_hit("r1"), _hit("r2")]),
        _fake_page_html([_hit("r3")]),
        _fake_page_html([_hit("r4")], is_last=True),
    ]
    calls = {"n": 0}

    def fake_get(self, url, *, json_response=False):
        html = pages[calls["n"]]
        calls["n"] += 1
        return html

    monkeypatch.setattr(HiringCafeConnector, "_get", fake_get)
    cfg = CONN.validate_config({"max_pages": 0, "fetch_details": False})
    progress: list[tuple[int, str | None]] = []
    results, _ = CONN._fetch_jobs_with_notes(cfg, on_progress=lambda c, n: progress.append((c, n)))

    # Cumulative count after each page, not per-job - lets the admin UI show
    # a running total climbing page by page during a long scrape.
    assert progress == [(2, None), (3, None), (4, None)]
    assert len(results) == 4


def test_on_progress_keeps_reporting_during_slow_detail_fetch(monkeypatch):
    """With fetch_details on, discovery can finish long before every job's
    full description has been fetched - on_progress must keep firing through
    that phase (as a status string, since the discovered count itself is
    already final) so a long run doesn't look stuck once paging is done."""
    html = _fake_page_html([_hit("r1"), _hit("r2"), _hit("r3")], is_last=True)
    monkeypatch.setattr(HiringCafeConnector, "_get", lambda self, url, **kw: html)
    monkeypatch.setattr(HiringCafeConnector, "_fetch_description", lambda self, hit: None)

    cfg = CONN.validate_config({"fetch_details": True})
    progress: list[tuple[int, str | None]] = []
    CONN._fetch_jobs_with_notes(cfg, on_progress=lambda c, n: progress.append((c, n)))

    detail_progress = [p for p in progress if p[1] is not None]
    assert detail_progress == [
        (3, "Fetching full descriptions: 1/3"),
        (3, "Fetching full descriptions: 2/3"),
        (3, "Fetching full descriptions: 3/3"),
    ]


def test_fetch_result_propagates_on_progress(monkeypatch):
    html = _fake_page_html([_hit("r1")], is_last=True)
    monkeypatch.setattr(HiringCafeConnector, "_get", lambda self, url, **kw: html)
    cfg = CONN.validate_config({"fetch_details": False})
    progress: list[tuple[int, str | None]] = []
    CONN.fetch_result(cfg, on_progress=lambda c, n: progress.append((c, n)))
    assert progress == [(1, None)]


# ---------------------------------------------------------------------------
# Regency early-exit must not apply to relevance-sorted (search) results
# ---------------------------------------------------------------------------

def _iso(days_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat().replace("+00:00", "Z")


def test_search_query_does_not_stop_early_on_one_old_hit_among_relevant_ones(monkeypatch):
    # Relevance-sorted: a job outside the 7-day window sits between two that
    # are inside it - the old bug stopped scanning right there.
    hits = [_hit_dated("recent1", _iso(1)), _hit_dated("old", _iso(60)), _hit_dated("recent2", _iso(2))]
    html = _fake_page_html(hits, is_last=True)
    monkeypatch.setattr(HiringCafeConnector, "_get", lambda self, url, **kw: html)

    cfg = CONN.validate_config({"search_query": "ai engineer", "days": 7, "fetch_details": False})
    results, notes = CONN._fetch_jobs_with_notes(cfg)

    assert [r["requisition_id"] for r in results] == ["recent1", "recent2"]
    assert any("relevance-sorted" in n for n in notes)


def test_default_feed_one_out_of_order_old_hit_does_not_stop_the_scan(monkeypatch):
    # Even the "newest-first" default feed isn't strictly chronological -
    # sponsored/featured listings can appear out of order within a page.
    # A single old hit sandwiched between recent ones must not end the whole
    # scan early (it silently did, before this fix - undercounting any run
    # that had the bad luck of meeting one sponsored/pinned old listing).
    page0 = _fake_page_html([_hit_dated("recent1", _iso(1)), _hit_dated("old", _iso(60))])
    page1 = _fake_page_html([_hit_dated("recent2", _iso(2))], is_last=True)
    calls = {"n": 0}

    def fake_get(self, url, *, json_response=False):
        html = [page0, page1][calls["n"]]
        calls["n"] += 1
        return html

    monkeypatch.setattr(HiringCafeConnector, "_get", fake_get)
    cfg = CONN.validate_config({"days": 7, "max_pages": 0, "fetch_details": False})
    results, notes = CONN._fetch_jobs_with_notes(cfg)

    assert [r["requisition_id"] for r in results] == ["recent1", "recent2"]
    assert calls["n"] == 2  # page1 was fetched too - one stray old hit didn't stop the scan
    assert any("newest-first" in n for n in notes)


def test_default_feed_still_stops_after_a_genuine_streak_of_old_hits(monkeypatch):
    # Once we've truly moved past the recency window, consecutive old hits
    # pile up fast - the scan still has to stop, bounding how much of a
    # massive default feed (hundreds of thousands of jobs) gets scanned.
    STREAK = 20
    page0 = _fake_page_html(
        [_hit_dated("recent", _iso(1))] + [_hit_dated(f"old{i}", _iso(60)) for i in range(STREAK)]
    )
    page1 = _fake_page_html([_hit_dated("never_reached", _iso(2))], is_last=True)
    calls = {"n": 0}

    def fake_get(self, url, *, json_response=False):
        html = [page0, page1][calls["n"]]
        calls["n"] += 1
        return html

    monkeypatch.setattr(HiringCafeConnector, "_get", fake_get)
    cfg = CONN.validate_config({"days": 7, "max_pages": 0, "fetch_details": False})
    results, notes = CONN._fetch_jobs_with_notes(cfg)

    assert [r["requisition_id"] for r in results] == ["recent"]
    assert calls["n"] == 1  # page1 was never fetched - the genuine streak stopped the scan
    assert any("newest-first" in n for n in notes)
