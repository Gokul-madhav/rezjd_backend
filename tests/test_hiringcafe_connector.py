"""HiringCafe connector: URL-paste mode, domain safety, and unlimited paging."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Optional

import pytest

from app import config as app_config
from app.services.jobs.base_connector import InvalidJobRecord
from app.services.jobs.base_connector import ConnectorConfigError, ConnectorFetchError
from app.services.jobs.hiringcafe_connector import HiringCafeConnector, _RetriesExhausted

CONN = HiringCafeConnector()


def _reset_rate_limit_state():
    # Class-level (shared across every instance/test) - isolate each test
    # from whatever an earlier one left behind.
    HiringCafeConnector._consecutive_429s = 0
    HiringCafeConnector._cooldown_until = 0.0
    HiringCafeConnector._working_profile = 0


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


def test_on_batch_called_once_per_page_before_moving_to_the_next(monkeypatch):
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
    batches: list[list[str]] = []
    results, _ = CONN._fetch_jobs_with_notes(
        cfg, on_batch=lambda hits: batches.append([h["requisition_id"] for h in hits])
    )

    # One call per page, with just that page's jobs - not the whole run's
    # jobs dumped at the end - so the caller can save each page as it goes.
    assert batches == [["r1", "r2"], ["r3"], ["r4"]]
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
        (1, "Page 0: fetching full descriptions 1/3"),
        (2, "Page 0: fetching full descriptions 2/3"),
        (3, "Page 0: fetching full descriptions 3/3"),
    ]


# ---------------------------------------------------------------------------
# _known_detailed: skip a redundant per-job request for a job ingestion
# already has a full description for (the dominant source of this
# connector's request volume on any recurring scrape).
# ---------------------------------------------------------------------------

def test_known_detailed_job_skips_the_per_job_description_request(monkeypatch):
    html = _fake_page_html([_hit("r1"), _hit("r2")], is_last=True)
    monkeypatch.setattr(HiringCafeConnector, "_get", lambda self, url, **kw: html)
    fetched_ids: list[str] = []
    monkeypatch.setattr(
        HiringCafeConnector, "_fetch_description",
        lambda self, hit: fetched_ids.append(hit["requisition_id"]) or None,
    )

    cfg = CONN.validate_config({"fetch_details": True})
    cfg["_known_detailed"] = {"r1": {"description": "<p>old</p>", "description_text": "old"}}
    CONN._fetch_jobs_with_notes(cfg)

    # r1 is already known - only r2 (genuinely new) triggers a request.
    assert fetched_ids == ["r2"]


def test_normalize_job_backfills_known_description_instead_of_erasing_it():
    raw = {
        "requisition_id": "r1",
        "apply_url": "https://hiringcafe.com/job/x-r1",
        "job_information": {"title": "Backend Engineer"},  # no description in this hit
        "v5_processed_job_data": {"company_name": "Acme"},
    }
    cfg = CONN.validate_config({})
    cfg["_known_detailed"] = {
        "r1": {"description": "<p>Great role.</p>", "description_text": "Great role."}
    }

    job = CONN.normalize_job(raw, cfg)

    # The missing per-job fetch didn't wipe out what we already knew.
    assert job.description_text == "Great role."
    assert "Great role" in (job.description or "")


def test_normalize_job_without_known_detailed_leaves_description_empty():
    # No fallback available (e.g. a genuinely new job, or fetch_details was
    # off from the start) - description legitimately stays empty, not an
    # error, just the normal "no detail fetched" case.
    raw = {
        "requisition_id": "r9",
        "apply_url": "https://hiringcafe.com/job/x-r9",
        "job_information": {"title": "Backend Engineer"},
        "v5_processed_job_data": {"company_name": "Acme"},
    }
    cfg = CONN.validate_config({})
    job = CONN.normalize_job(raw, cfg)
    assert not job.description_text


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


# ---------------------------------------------------------------------------
# _get(): 429 handling - the cooldown must grow with repeated 429s (a flat
# ~30s every time was never actually giving Cloudflare room to calm down)
# and reset on the next success.
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, status_code: int, text: str = "", headers: Optional[dict] = None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}

    def json(self):
        return {}


def _patch_get_internals(monkeypatch, statuses):
    """Make _get() run instantly and return canned statuses in sequence."""
    monkeypatch.setattr("app.services.jobs.hiringcafe_connector.time.sleep", lambda *_: None)
    monkeypatch.setattr("app.services.jobs.hiringcafe_connector.random.uniform", lambda a, b: 0.0)
    monkeypatch.setattr(HiringCafeConnector, "_wait_cooldown", lambda self: None)
    responses = iter(statuses)
    log = {"profiles": [], "closed": 0}

    class _FakeSession:
        def close(self):
            log["closed"] += 1

        def get(self, url, timeout=None):
            status = next(responses)
            text = '<script id="__NEXT_DATA__" type="application/json">{}</script>' if status == 200 else ""
            return _FakeResponse(status, text)

    def _new_session(self, attempt):
        log["profiles"].append(attempt)
        return _FakeSession()

    monkeypatch.setattr(HiringCafeConnector, "_new_session", _new_session)
    return log


def test_get_remembers_the_profile_that_worked_and_closes_sessions(monkeypatch):
    _reset_rate_limit_state()
    log = _patch_get_internals(monkeypatch, [403, 200, 200])
    CONN._get("https://hiringcafe.com/classic")
    CONN._get("https://hiringcafe.com/classic")
    assert log == {"profiles": [0, 1, 1], "closed": 3}  # no second 403
    _reset_rate_limit_state()


def _run_with_descriptions(monkeypatch, outcomes, **config):
    """Scrape one page; each outcome is True (description ok) or False (refused)."""
    hits = [_hit(f"r{i}") for i in range(1, len(outcomes) + 1)]
    html = _fake_page_html(hits, is_last=True)
    monkeypatch.setattr(HiringCafeConnector, "_get", lambda self, url, **kw: html)
    remaining, asked, saved = iter(outcomes), [], []

    def describe(self, hit):
        asked.append(hit["requisition_id"])
        if not next(remaining):
            raise _RetriesExhausted("failed after 5 attempts (HTTP 403).")
        return {"job_information": {"description": "ok"}}

    monkeypatch.setattr(HiringCafeConnector, "_fetch_description", describe)
    cfg = CONN.validate_config({"days": 0, "max_pages": 1, **config})
    error = None
    try:
        CONN._fetch_jobs_with_notes(cfg, on_batch=lambda b: saved.extend(h["requisition_id"] for h in b))
    except ConnectorFetchError as exc:
        error = exc
    return asked, saved, error


@pytest.mark.parametrize("batch", [None, 1])
def test_run_gives_up_after_three_refused_descriptions_in_a_row(monkeypatch, batch):
    config = {"save_batch_size": batch} if batch else {}
    asked, saved, error = _run_with_descriptions(monkeypatch, [True, False, False, False, True, True], **config)
    assert asked == ["r1", "r2", "r3", "r4"]  # stopped, did not grind on
    assert saved == ["r1"] and "403" in str(error)


def test_isolated_refusals_do_not_stop_the_run_or_lose_jobs(monkeypatch):
    _, saved, error = _run_with_descriptions(monkeypatch, [False, False, True, False, True, False])
    assert error is None and sorted(saved) == ["r1", "r2", "r3", "r4", "r5", "r6"]


def test_consecutive_429s_grow_the_cooldown(monkeypatch):
    _reset_rate_limit_state()
    cooldowns: list[float] = []
    monkeypatch.setattr(HiringCafeConnector, "_set_cooldown", lambda self, seconds: cooldowns.append(seconds))
    _patch_get_internals(monkeypatch, [429] * app_config.HIRINGCAFE_MAX_RETRIES)

    with pytest.raises(ConnectorFetchError):
        CONN._get("https://hiringcafe.com/classic")

    assert len(cooldowns) == app_config.HIRINGCAFE_MAX_RETRIES
    # Each 429 in this streak escalates past the one before it (until the cap).
    assert cooldowns == sorted(cooldowns)
    assert cooldowns[1] > cooldowns[0]
    assert cooldowns[-1] <= 180.0  # capped - a run must still eventually finish


def test_success_resets_the_429_streak_for_the_next_call(monkeypatch):
    _reset_rate_limit_state()
    cooldowns: list[float] = []
    monkeypatch.setattr(HiringCafeConnector, "_set_cooldown", lambda self, seconds: cooldowns.append(seconds))

    _patch_get_internals(monkeypatch, [429, 429, 200])
    CONN._get("https://hiringcafe.com/classic")
    assert HiringCafeConnector._consecutive_429s == 0  # the 200 reset it
    first_call_cooldowns = list(cooldowns)

    cooldowns.clear()
    _patch_get_internals(monkeypatch, [429, 200])
    CONN._get("https://hiringcafe.com/classic")
    # Starts back at the base cooldown, not continuing to escalate from the
    # previous call's streak of 2.
    assert cooldowns[0] == first_call_cooldowns[0]


# url mode + recency window
def _state_of(url):
    import json as _json
    from urllib.parse import parse_qs as _pq, urlparse as _up
    return _json.loads(_pq(_up(url).query)["searchState"][0])


def test_url_mode_applies_days_window_to_search_state():
    cfg = CONN.validate_config({
        "url": "https://hiringcafe.com/classic?searchState=%7B%22searchQuery%22%3A%22x%22%7D", "days": 7,
    })
    state = _state_of(CONN.endpoint(cfg))
    assert state["searchQuery"] == "x"
    assert state["dateFetchedPastNDays"] == 14  # "Past week" bucket


def test_url_mode_applies_minutes_window_to_search_state():
    cfg = CONN.validate_config({
        "url": "https://hiringcafe.com/classic?searchState=%7B%22dateFetchedPastNDays%22%3A61%7D", "minutes": 60,
    })
    assert _state_of(CONN.endpoint(cfg))["dateFetchedPastNDays"] == 2  # "Past 24 hours"


def test_url_mode_without_window_leaves_link_unchanged():
    url = "https://hiringcafe.com/classic?searchState=%7B%22dateFetchedPastNDays%22%3A61%7D"
    assert CONN.endpoint(CONN.validate_config({"url": url})) == url


# save_batch_size: save every N jobs as they are scraped
@pytest.mark.parametrize("size,expected", [
    (None, [["r1", "r2", "r3", "r4", "r5"]]),
    (1, [["r1"], ["r2"], ["r3"], ["r4"], ["r5"]]),
    (2, [["r1", "r2"], ["r3", "r4"], ["r5"]]),
    (3, [["r1", "r2", "r3"], ["r4", "r5"]]),
])
def test_save_batch_size_hands_jobs_to_on_batch_in_chunks(monkeypatch, size, expected):
    html = _fake_page_html([_hit(f"r{i}") for i in range(1, 6)], is_last=True)
    monkeypatch.setattr(HiringCafeConnector, "_get", lambda self, url, **kw: html)
    raw = {"max_pages": 1, "days": 0, "fetch_details": False}
    if size:
        raw["save_batch_size"] = size
    batches = []
    results, _ = CONN._fetch_jobs_with_notes(
        CONN.validate_config(raw), on_batch=lambda b: batches.append([h["requisition_id"] for h in b])
    )
    assert batches == expected
    assert [r["requisition_id"] for r in results] == ["r1", "r2", "r3", "r4", "r5"]


@pytest.mark.parametrize("bad", [-1, 41, "x"])
def test_save_batch_size_rejects_bad_values(bad):
    with pytest.raises(ConnectorConfigError):
        CONN.validate_config({"save_batch_size": bad})


def test_normalize_job_completes_the_feeds_own_apply_links():
    """The feed switched from full employer addresses to "/applyclick/..."."""
    raw = {
        "requisition_id": "r5", "apply_url": "/applyclick/0/r5",
        "job_information": {"title": "Backend Engineer"}, "v5_processed_job_data": {"company_name": "Acme"},
    }
    cfg = CONN.validate_config({})
    assert CONN.normalize_job(raw, cfg).application_url == "https://hiringcafe.com/applyclick/0/r5"
    for bad in ("//evil.example/x", "javascript:alert(1)", "", None):
        with pytest.raises(InvalidJobRecord):
            CONN.normalize_job({**raw, "apply_url": bad}, cfg)
