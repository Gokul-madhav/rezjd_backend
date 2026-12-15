"""HiringCafe aggregator connector.

HiringCafe (https://hiringcafe.com) aggregates postings from many employer
ATS boards behind Cloudflare's bot challenge. Unlike the other connectors in
this package, it is not an authorized/official API - the project's general
policy (see source_registry.py) is to avoid sources that actively block
automated collection. This connector exists as a deliberate, accepted
exception for this project; keep that in mind before enabling it broadly.

Endpoint: https://hiringcafe.com/classic (Next.js; the full page payload is
embedded as JSON in a `__NEXT_DATA__` script tag rather than a documented
API). Cloudflare is bypassed with curl_cffi's browser TLS/HTTP2
impersonation - no headless browser required, but fragile to Cloudflare
policy changes.

Configuration (``job_sources.configuration``):
    url            optional  a full hiringcafe.com/classic search URL (e.g.
                              copied from your browser's address bar, with
                              its own searchState). When set, this is used
                              exactly as given instead of being built from
                              search_query/days/worldwide below, and
                              max_pages/days both default to "no limit"
                              (0) unless explicitly set too - pasting a link
                              means "scrape exactly what this search shows,
                              to the end", not a truncated sample.
    search_query   optional  free-text query (e.g. "data analyst"); ignored
                              when url is set
    days           optional  only jobs posted in the last N days (default 7,
                              or 0/all-time when url is set); 0 = all time;
                              ignored when minutes is set
    minutes        optional  only jobs posted in the last N minutes (1-10080,
                              i.e. up to 7 days) - for a tighter window than
                              days allows (e.g. 30/60/120/360 minutes).
                              HiringCafe's own search can't filter below a
                              day, so this still requests at least its
                              smallest ("last 1 day") bucket and then filters
                              each job's posted time locally to the exact
                              window - takes priority over days when both
                              are set
    worldwide      optional  bool, default true (HiringCafe otherwise
                              geo-locates results to the scraper's own IP);
                              ignored when url is set
    max_pages      optional  pages to scan per run, 40 jobs/page (default
                              from HIRINGCAFE_DEFAULT_MAX_PAGES, or 0/no
                              limit when url is set); 0 = scrape to the last
                              page (still bounded by
                              JOB_INGESTION_MAX_JOBS_PER_SOURCE)
    fetch_details  optional  bool, default true - fetch full descriptions
                              via HiringCafe's lightweight description API
    save_batch_size optional int 1-40: save every N jobs to the database
                              as soon as they are scraped (with their
                              descriptions), then continue with the next
                              ones; omitted/0 = save once per 40-job page
    stale_days     optional  override the expiry threshold
"""
from __future__ import annotations

import itertools
import json
import logging
import random
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional
from urllib.parse import quote, urlparse, urlunparse, parse_qs, urlencode

import httpx

from app import config as app_config
from app.services.jobs.base_connector import (
    ConnectorConfigError,
    ConnectorFetchError,
    FetchResult,
    InvalidJobRecord,
    JobSourceConnector,
    NormalizedJob,
    enrich_from_description,
    html_fields,
)
from app.services.jobs.normalization import (
    clean_text,
    country_from_code,
    normalize_currency,
    normalize_employment_type,
    normalize_workplace_type,
    parse_datetime,
    safe_url,
    to_decimal,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://hiringcafe.com"
CLASSIC_URL = f"{BASE_URL}/classic"
NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.DOTALL
)
JOB_LINK_RE = re.compile(r'href="(/job/[^"#?]+)"')
# Only fingerprints Cloudflare currently lets through (chrome120/124/131 and
# the newest chrome142/edge profiles get a 403 "Just a moment..." challenge).
IMPERSONATIONS = ["chrome", "chrome136", "safari17_0"]

# HiringCafe's fixed recency buckets: (searchState value, window in days).
_RECENCY_BUCKETS: list[tuple[int, int]] = [
    (2, 1), (4, 3), (14, 7), (21, 14), (29, 21), (61, 30), (91, 60),
    (121, 90), (151, 120), (181, 150), (211, 180), (750, 365),
]

_SENIORITY_MAP = {
    "internship level": "intern", "entry level": "junior", "associate level": "junior",
    "mid level": "mid", "senior level": "senior", "manager level": "lead",
    "director level": "director", "executive level": "executive",
}


def _safe_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _map_recent_days(days: int) -> int:
    if days <= 0:
        return -1
    for value, window in _RECENCY_BUCKETS:
        if days <= window:
            return value
    return -1


class _CloudflareChallenge(RuntimeError):
    pass


class _RetriesExhausted(ConnectorFetchError):
    """Every attempt was refused (403/429/503) or failed to connect."""


class HiringCafeConnector(JobSourceConnector):
    provider = "hiringcafe"
    source_type = "aggregator"
    returns_complete_listing = True

    # Class-level (not per-call) so every caller - the scheduler and any
    # concurrent admin-triggered run - shares one cooldown clock. A 429 from
    # one source should throttle every other hiringcafe fetch too, instead
    # of each one independently retrying into the same rate limit.
    _cooldown_lock = threading.Lock()
    _cooldown_until = 0.0
    # How many 429s we've hit in a row (reset on the next 200). Cloudflare
    # kept rate-limiting almost every request in practice - a flat ~30s
    # cooldown every single time never gave it room to actually calm down,
    # so repeated 429s now grow the wait instead of repeating the same one.
    _consecutive_429s = 0
    # Serializes the actual network call across every concurrent caller (the
    # scheduler tick and a manual "Scrape now" can and do overlap) so this
    # process never has two HiringCafe requests in flight at the same
    # instant - the single biggest avoidable cause of tripping its limiter.
    _request_lock = threading.Lock()
    # Index of the fingerprint that last got a 200. Starting from it means a
    # 403 on one profile is paid for once, not again on every request.
    _working_profile = 0

    @property
    def default_stale_days(self) -> int:  # type: ignore[override]
        return app_config.JOB_STALE_DAYS_HIRINGCAFE

    def _wait_cooldown(self) -> None:
        while True:
            with HiringCafeConnector._cooldown_lock:
                remaining = HiringCafeConnector._cooldown_until - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 2.0))

    def _set_cooldown(self, seconds: float) -> None:
        with HiringCafeConnector._cooldown_lock:
            HiringCafeConnector._cooldown_until = max(
                HiringCafeConnector._cooldown_until, time.monotonic() + max(0.0, seconds)
            )

    def _bump_429_streak(self) -> int:
        with HiringCafeConnector._cooldown_lock:
            HiringCafeConnector._consecutive_429s += 1
            return HiringCafeConnector._consecutive_429s

    def _reset_429_streak(self) -> None:
        with HiringCafeConnector._cooldown_lock:
            HiringCafeConnector._consecutive_429s = 0

    # -- Config ---------------------------------------------------------

    @staticmethod
    def _clean_pasted_url(raw: str) -> str:
        """Validate a pasted hiringcafe.com link and strip any page= param."""
        text = str(raw).strip()
        try:
            parsed = urlparse(text)
        except ValueError as exc:
            raise ConnectorConfigError("url is not a valid URL.") from exc
        host = parsed.netloc.lower()
        if parsed.scheme != "https" or not (host == "hiringcafe.com" or host.endswith(".hiringcafe.com")):
            raise ConnectorConfigError("url must be a https://hiringcafe.com link.")
        query = parse_qs(parsed.query)
        query.pop("page", None)
        new_query = urlencode({k: v[0] for k, v in query.items()})
        return urlunparse(parsed._replace(query=new_query))

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict):
            raise ConnectorConfigError("Configuration must be an object.")
        cleaned: dict[str, Any] = {}

        pasted_url = config.get("url")
        if pasted_url:
            cleaned["url"] = self._clean_pasted_url(pasted_url)
        else:
            query = clean_text(config.get("search_query"), 200)
            if query:
                cleaned["search_query"] = query
            cleaned["worldwide"] = bool(config.get("worldwide", True))

        minutes = config.get("minutes")
        if minutes is not None:
            try:
                minutes = int(minutes)
            except (TypeError, ValueError) as exc:
                raise ConnectorConfigError("minutes must be an integer.") from exc
            if not 1 <= minutes <= 10080:
                raise ConnectorConfigError("minutes must be between 1 and 10080 (7 days).")
            cleaned["minutes"] = minutes

        # A pasted link means "scrape exactly what this search shows, to the
        # end" - default days/max_pages to "no extra limit" unless the admin
        # explicitly set them too (layering an additional local cutoff).
        has_url = "url" in cleaned
        if "days" in config:
            days = config["days"]
        elif has_url:
            days = 0
        elif minutes is not None:
            # HiringCafe's own search bucket can't go below a day - request
            # the smallest one that still covers the window (the minute cutoff
            # below does the real, precise filtering).
            days = max(1, -(-minutes // 1440))
        else:
            days = 7
        try:
            days = int(days)
        except (TypeError, ValueError) as exc:
            raise ConnectorConfigError("days must be an integer.") from exc
        if not 0 <= days <= 1095:
            raise ConnectorConfigError("days must be between 0 (all time) and 1095.")
        cleaned["days"] = days

        max_pages = config.get("max_pages", 0 if has_url else app_config.HIRINGCAFE_DEFAULT_MAX_PAGES)
        try:
            max_pages = int(max_pages)
        except (TypeError, ValueError) as exc:
            raise ConnectorConfigError("max_pages must be an integer.") from exc
        if not 0 <= max_pages <= 1000:
            raise ConnectorConfigError("max_pages must be between 0 (no limit) and 1000.")
        cleaned["max_pages"] = max_pages

        cleaned["fetch_details"] = bool(config.get("fetch_details", True))

        save_batch_size = config.get("save_batch_size")
        if save_batch_size not in (None, "", 0, "0"):
            try:
                save_batch_size = int(save_batch_size)
            except (TypeError, ValueError) as exc:
                raise ConnectorConfigError("save_batch_size must be an integer.") from exc
            if not 1 <= save_batch_size <= 40:
                raise ConnectorConfigError("save_batch_size must be between 1 and 40 (0/off = once per page).")
            cleaned["save_batch_size"] = save_batch_size
        if config.get("stale_days") is not None:
            try:
                stale_days = int(config["stale_days"])
            except (TypeError, ValueError) as exc:
                raise ConnectorConfigError("stale_days must be an integer.") from exc
            if not 1 <= stale_days <= 365:
                raise ConnectorConfigError("stale_days must be between 1 and 365.")
            cleaned["stale_days"] = stale_days
        return cleaned

    def _search_state(self, config: dict[str, Any]) -> dict[str, Any]:
        state: dict[str, Any] = {}
        if config.get("search_query"):
            # HiringCafe's live site filters on `searchQuery`; a key named
            # `jobTitleQuery` looks plausible but is silently ignored.
            state["searchQuery"] = config["search_query"]
        bucket = _map_recent_days(config.get("days", 7))
        if bucket != -1:
            state["dateFetchedPastNDays"] = bucket
        if config.get("worldwide", True):
            # Without this, HiringCafe geo-locates results to the server's IP.
            state["defaultToUserLocation"] = False
        return state

    @staticmethod
    def _apply_recency_to_url(url: str, config: dict[str, Any]) -> str:
        """Make a pasted link's own date filter cover the chosen recency window.

        With no explicit window (days 0 and no minutes) the link is returned
        unchanged. Otherwise the link's ``searchState.dateFetchedPastNDays``
        is set to the smallest HiringCafe bucket covering the window, so the
        server-side search matches it; the exact cutoff is still applied
        per job locally.
        """
        minutes = config.get("minutes")
        days = max(1, -(-int(minutes) // 1440)) if minutes else int(config.get("days") or 0)
        bucket = _map_recent_days(days)
        if bucket == -1:
            return url
        parsed = urlparse(url)
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        try:
            state = json.loads(query["searchState"]) if query.get("searchState") else {}
        except (ValueError, json.JSONDecodeError):
            return url  # unknown shape - leave the link alone
        if not isinstance(state, dict):
            return url
        state["dateFetchedPastNDays"] = bucket
        query["searchState"] = json.dumps(state, separators=(",", ":"), ensure_ascii=False)
        return urlunparse(parsed._replace(query=urlencode(query)))

    def endpoint(self, config: dict[str, Any]) -> str:
        if config.get("url"):
            return self._apply_recency_to_url(config["url"], config)
        state = self._search_state(config)
        if not state:
            return CLASSIC_URL
        encoded = quote(json.dumps(state, separators=(",", ":"), ensure_ascii=False), safe="")
        return f"{CLASSIC_URL}?searchState={encoded}"

    # -- HTTP (Cloudflare-safe) ------------------------------------------

    def _new_session(self, attempt: int):
        from curl_cffi import requests as curl_requests

        target = IMPERSONATIONS[attempt % len(IMPERSONATIONS)]
        try:
            session = curl_requests.Session(impersonate=target)
        except Exception:
            session = curl_requests.Session(impersonate="chrome")
        # No extra headers: curl_cffi already sends the impersonated browser's
        # own header set, and overriding Accept-Language/Cache-Control/Referer
        # makes the request inconsistent with that fingerprint - Cloudflare
        # answers every such request with a 403 challenge.
        return session

    def _get(self, url: str, *, json_response: bool = False) -> Any:
        try:
            from curl_cffi import requests as curl_requests  # noqa: F401
        except ImportError as exc:
            raise ConnectorFetchError(
                "curl_cffi is required for the RezJd aggregator connector "
                "(pip install curl_cffi)."
            ) from exc

        attempts = app_config.HIRINGCAFE_MAX_RETRIES
        last_error = "unknown error"
        for attempt in range(1, attempts + 1):
            # Any recent 429 (from this call or a concurrent one) is waited
            # out before trying again, instead of retrying blindly into an
            # active rate limit.
            self._wait_cooldown()
            if attempt > 1:
                time.sleep(min(20.0, 1.5 * (2 ** (attempt - 2))))
            else:
                # Jittered, not a fixed metronome - a perfectly periodic
                # request interval is itself a bot signal. Random between
                # 1x and 2x the configured base delay.
                base_delay = app_config.HIRINGCAFE_REQUEST_DELAY_SECONDS
                time.sleep(base_delay * random.uniform(1.0, 2.0))
            profile = HiringCafeConnector._working_profile + attempt - 1
            session = self._new_session(profile)
            try:
                # Only one HiringCafe request in flight at a time, process-
                # wide - two sources (or a scheduled tick overlapping a
                # manual "Scrape now") firing in parallel doubles the
                # effective request rate for no benefit.
                with HiringCafeConnector._request_lock:
                    response = session.get(url, timeout=app_config.HIRINGCAFE_TIMEOUT_SECONDS)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            finally:
                session.close()  # otherwise every request leaks a curl handle
            status = int(response.status_code)
            text = response.text or ""
            if status == 200:
                self._reset_429_streak()
                HiringCafeConnector._working_profile = profile % len(IMPERSONATIONS)
                if json_response:
                    try:
                        payload = response.json()
                    except Exception:
                        payload = None
                    if isinstance(payload, dict):
                        return payload
                elif "__NEXT_DATA__" in text:
                    return text
            last_error = f"HTTP {status}"
            head = text[:3000].lower()
            if status == 429:
                retry_after = 0.0
                try:
                    retry_after = float(response.headers.get("Retry-After") or 0)
                except (TypeError, ValueError):
                    retry_after = 0.0
                streak = self._bump_429_streak()
                # Grow the wait with repeated 429s instead of repeating the
                # same ~30s every time - that never actually gave Cloudflare
                # room to calm down when it kept rate-limiting us right after
                # each cooldown ended. Capped so a run still finishes.
                base_cooldown = max(30.0, retry_after) * (2 ** min(streak - 1, 4))
                cooldown = min(180.0, base_cooldown) + random.uniform(0, 5.0)
                self._set_cooldown(cooldown)
                logger.warning(
                    "Rate limited (429) on attempt %d/%d (streak %d) - cooling down %.0fs",
                    attempt, attempts, streak, cooldown,
                )
                continue
            if status not in (403, 503) and "just a moment" not in head and "cf-chl" not in head:
                raise ConnectorFetchError(f"RezJd aggregator request failed: {last_error}")
        raise _RetriesExhausted(f"RezJd aggregator request failed after {attempts} attempts ({last_error}).")

    @staticmethod
    def _next_data(html: str) -> dict[str, Any]:
        match = NEXT_DATA_RE.search(html)
        if not match:
            raise ConnectorFetchError("Could not find __NEXT_DATA__ in the RezJd aggregator page.")
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            raise ConnectorFetchError(f"Invalid __NEXT_DATA__ JSON: {exc}") from exc

    @staticmethod
    def _display_hits(html: str, page_props: dict[str, Any]) -> list[dict[str, Any]]:
        hits = page_props.get("ssrHits") or []
        if not isinstance(hits, list):
            return []
        page_size = int(page_props.get("ssrPageSize") or 0)
        by_requisition = {
            str(h.get("requisition_id")): h for h in hits
            if isinstance(h, dict) and h.get("requisition_id")
        }
        displayed: list[dict[str, Any]] = []
        seen: set[str] = set()
        for match in JOB_LINK_RE.finditer(html):
            requisition_id = match.group(1).rstrip("/").rsplit("-", 1)[-1]
            if requisition_id in seen:
                continue
            seen.add(requisition_id)
            displayed.append(by_requisition.get(requisition_id) or {"requisition_id": requisition_id})
            if page_size and len(displayed) >= page_size:
                break
        return displayed or [h for h in hits if isinstance(h, dict)]

    def _fetch_description(self, hit: dict[str, Any]) -> Optional[dict[str, Any]]:
        object_id = hit.get("objectID") or hit.get("id")
        if not object_id:
            return None
        url = f"{BASE_URL}/api/job-description?id={quote(str(object_id), safe='')}"
        try:
            payload = self._get(url, json_response=True)
        except _RetriesExhausted:
            raise  # refused, not just missing: the caller counts these
        except ConnectorFetchError:
            return None
        job = payload.get("job") if isinstance(payload, dict) else None
        return job if isinstance(job, dict) else None

    # -- Fetch ------------------------------------------------------------

    @staticmethod
    def _assumed_sorted_by_date(config: dict[str, Any]) -> bool:
        """True only when the feed is the plain, unfiltered "Latest jobs"
        list - verified newest-first. A text search (`searchQuery`, set
        directly or embedded in a pasted url) ranks by relevance instead, so
        an older job can legitimately appear before many newer, more
        relevant ones; treating the first old hit as "end of the window" in
        that case would truncate the scan after just a handful of jobs.
        """
        if config.get("search_query"):
            return False
        url = config.get("url")
        if url:
            try:
                raw = parse_qs(urlparse(url).query).get("searchState", [None])[0]
                state = json.loads(raw) if raw else {}
            except (ValueError, json.JSONDecodeError):
                return False  # unknown shape - don't risk assuming sorted
            if isinstance(state, dict) and state.get("searchQuery"):
                return False
        return True

    def _fetch_jobs_with_notes(
        self, config: dict[str, Any], *, client: Optional[httpx.Client] = None,
        on_progress: Optional[Callable[[int, Optional[str]], None]] = None,
        on_batch: Optional[Callable[[list[dict[str, Any]]], None]] = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Core fetch, returning (results, admin-visible notes).

        Uses only local state (no ``self`` mutation) since this connector is
        a shared singleton that may run concurrently for multiple sources.
        ``on_progress``, if given, is called after every page with the
        running hit count - so an admin watching a long "scrape to the last
        page" run sees the count climb in near-real-time instead of staring
        at zero until it finishes, plus a status string during the
        (typically slower) per-job description-fetch phase.

        ``on_batch``, if given, is called once per page with that page's
        fully-detailed hits - *before* moving on to the next page, not after
        every page has been scanned. This lets the caller persist each
        page's jobs immediately, so a run that fails partway through (e.g.
        exhausts its retries on a 429) has already saved everything up to
        that point instead of losing the whole run.
        """
        max_pages = config.get("max_pages", app_config.HIRINGCAFE_DEFAULT_MAX_PAGES)
        minutes = config.get("minutes")
        days = config.get("days", 7)
        if minutes:
            cutoff = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        elif days and days > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        else:
            cutoff = None
        sorted_by_date = self._assumed_sorted_by_date(config)
        base_url = self.endpoint(config)
        separator = "&" if "?" in base_url else "?"
        results: list[dict[str, Any]] = []
        page_urls: list[str] = []
        # Even the "newest-first" default feed isn't strictly chronological -
        # sponsored/featured listings can appear out of order within a page.
        # One isolated old hit shouldn't end the whole scan (it did, before
        # this fix, silently undercounting any run that had the bad luck of
        # meeting one early); only a real run of consecutive old hits means
        # the window has genuinely ended. Counted across pages, not reset per
        # page, since a stale run can straddle a page boundary too.
        STALE_STREAK_LIMIT = 20
        consecutive_old = 0
        # 0 = no page limit - scrape to the last page, bounded only by
        # JOB_INGESTION_MAX_JOBS_PER_SOURCE and the recency cutoff below.
        page_range = itertools.count() if max_pages == 0 else range(max_pages)
        fetch_details = config.get("fetch_details", True)
        known_detailed = config.get("_known_detailed") or {}
        # Guardrail: without this, once Cloudflare starts refusing requests a
        # run would grind through every remaining job, retrying each one.
        # Jobs whose description was refused wait here: they are saved without
        # one if requests start working again, and dropped if the run gives up
        # (so such a run is not mistaken for one that made progress).
        refused: list[dict[str, Any]] = []
        # Admin pause/stop hook (see run_control.py): blocks while paused,
        # raises RunStopped on stop. A no-op outside an ingestion run.
        checkpoint: Callable[[], None] = config.get("_checkpoint") or (lambda: None)
        for page in page_range:
            checkpoint()
            page_url = f"{base_url}{separator}page={page}"
            page_urls.append(page_url)
            html = self._get(page_url)
            data = self._next_data(html)
            page_props = (data.get("props") or {}).get("pageProps") or {}
            hits = self._display_hits(html, page_props)
            if not hits:
                break

            boundary_reached = False
            page_hits: list[dict[str, Any]] = []
            for hit in hits:
                posted = parse_datetime((hit.get("v5_processed_job_data") or {}).get("estimated_publish_date"))
                too_old = cutoff is not None and posted is not None and posted < cutoff
                if too_old:
                    if sorted_by_date:
                        consecutive_old += 1
                        if consecutive_old >= STALE_STREAK_LIMIT:
                            # A real run of old hits, not just one out-of-order
                            # listing - the window has genuinely ended.
                            boundary_reached = True
                            break
                        continue
                    # Relevance-sorted results: this one hit is outside the
                    # window, but later hits on this page (or later pages)
                    # may still be both relevant and recent - skip, don't stop.
                    continue
                consecutive_old = 0
                page_hits.append(hit)
                if len(results) + len(page_hits) >= app_config.JOB_INGESTION_MAX_JOBS_PER_SOURCE:
                    boundary_reached = True
                    break

            # Each page's jobs get their full descriptions fetched - and are
            # handed to the caller via on_batch - before moving to the next
            # page, not after every page has been scanned. That way a run
            # that fails partway (e.g. exhausts its 429 retries on page 40)
            # has already saved everything through page 39, instead of
            # losing the whole run's work because nothing was persisted yet.
            # save_batch_size N > 0: hand every N fully-detailed jobs to
            # on_batch (i.e. save them to the database) before scraping the
            # next ones, instead of once per 40-job page.
            batch_size = config.get("save_batch_size") or 0
            pending: list[dict[str, Any]] = []

            def _flush() -> None:
                if on_batch is not None and pending:
                    on_batch(list(pending))
                pending.clear()

            for index, hit in enumerate(page_hits):
                if fetch_details:
                    if str(hit.get("requisition_id")) not in known_detailed:
                        try:
                            checkpoint()
                        except Exception:
                            # Stopping: save the jobs already detailed on
                            # this page before giving up the rest.
                            _flush()
                            raise
                        try:
                            detail = self._fetch_description(hit)
                        except _RetriesExhausted:
                            refused.append(hit)
                            if len(refused) >= app_config.JOB_SOURCE_FAILURE_LIMIT:
                                _flush()  # keep what was already scraped
                                raise
                            continue
                        results.extend(refused)
                        pending.extend(refused)
                        refused.clear()
                        if detail:
                            for key, value in detail.items():
                                if isinstance(value, dict) and isinstance(hit.get(key), dict):
                                    hit[key] = {**hit[key], **value}
                                else:
                                    hit[key] = value
                results.append(hit)
                pending.append(hit)
                if batch_size and len(pending) >= batch_size:
                    _flush()
                if fetch_details and on_progress is not None:
                    on_progress(
                        len(results),
                        f"Page {page}: fetching full descriptions {index + 1}/{len(page_hits)}",
                    )
            _flush()  # the rest of the page (or the whole page when batching is off)

            if on_progress is not None:
                on_progress(len(results), None)

            is_last = bool(page_props.get("ssrIsLastPage"))
            if boundary_reached or is_last:
                break

        if refused:  # too few to give up on: save them without a description
            results.extend(refused)
            if on_batch is not None:
                on_batch(list(refused))

        notes = [f"Search URL: {base_url}"]
        if len(page_urls) > 1:
            notes.append(
                f"Scanned {len(page_urls)} page(s), e.g. {page_urls[0]} ... {page_urls[-1]}"
            )
        else:
            notes.append(f"Scanned 1 page: {page_urls[0]}" if page_urls else "No pages scanned.")
        if cutoff is not None:
            window = f"last {minutes} minute(s)" if minutes else f"last {days} day(s)"
            notes.append(
                f"Recency: {window}, assumed newest-first, stopped after {STALE_STREAK_LIMIT} consecutive older jobs."
                if sorted_by_date else
                f"Recency: {window}, relevance-sorted results, filtered per-job instead of stopping early."
            )
        return results, notes

    def fetch_jobs(
        self, config: dict[str, Any], *, client: Optional[httpx.Client] = None
    ) -> list[dict[str, Any]]:
        results, _ = self._fetch_jobs_with_notes(config, client=client)
        return results

    def fetch_result(
        self, config: dict[str, Any], *, client: Optional[httpx.Client] = None,
        on_progress: Optional[Callable[[int, Optional[str]], None]] = None,
        on_batch: Optional[Callable[[list[dict[str, Any]]], None]] = None,
    ) -> FetchResult:
        results, notes = self._fetch_jobs_with_notes(
            config, client=client, on_progress=on_progress, on_batch=on_batch
        )
        return FetchResult(results, self.returns_complete_listing, notes, {})

    # -- Normalize ----------------------------------------------------------

    def normalize_job(self, raw: dict[str, Any], config: dict[str, Any]) -> NormalizedJob:
        requisition_id = raw.get("requisition_id")
        if not requisition_id:
            raise InvalidJobRecord("RezJd aggregator hit without requisition_id.")
        job_info = raw.get("job_information") or {}
        v5 = raw.get("v5_processed_job_data") or {}
        company_data = raw.get("enriched_company_data") or {}
        attributed = raw.get("attributed_org") or {}

        title = clean_text(job_info.get("title") or job_info.get("job_title_raw"), 300)
        company = clean_text(v5.get("company_name") or attributed.get("name"), 200)
        apply_url = str(raw.get("apply_url") or "").strip()
        if apply_url.startswith("/") and not apply_url.startswith("//"):
            # Since December 2026 the feed gives its own redirect ("/applyclick/...")
            # instead of the employer's full address.
            apply_url = BASE_URL + apply_url
        apply_url = safe_url(apply_url)
        if not title or not company or not apply_url:
            raise InvalidJobRecord("RezJd aggregator hit missing title, company or apply_url.")

        description, description_text = html_fields(job_info.get("description"))
        if not description_text:
            # Either the detail-fetch was deliberately skipped (already have
            # this job's description from a previous run - see
            # _fetch_jobs_with_notes) or HiringCafe genuinely returned
            # nothing. Either way, reuse what's already known rather than
            # normalizing to empty and overwriting a good stored value with
            # nothing.
            known = (config.get("_known_detailed") or {}).get(str(requisition_id))
            if known:
                description, description_text = known.get("description"), known.get("description_text")

        countries = v5.get("workplace_countries") or []
        cities = v5.get("workplace_cities") or []
        country = country_from_code(countries[0]) if countries else None
        city = clean_text(cities[0], 120) if cities else None
        location = clean_text(v5.get("formatted_workplace_location"), 300)
        workplace_raw = v5.get("workplace_type")

        commitment = v5.get("commitment") or []
        employment_raw = commitment[0] if commitment else None

        salary_min, salary_max, currency, period = self._compensation(v5)

        seniority_raw = clean_text(v5.get("seniority_level"), 30)
        seniority = _SENIORITY_MAP.get((seniority_raw or "").lower())

        tools = v5.get("technical_tools") or []
        required_skills = [clean_text(t, 100) for t in tools if clean_text(t, 100)]

        job = NormalizedJob(
            external_id=str(requisition_id),
            title=title,
            company_name=company,
            company_website=safe_url(
                company_data.get("homepage_uri") or attributed.get("website")
            ),
            application_url=apply_url,
            description=description,
            description_text=description_text,
            employment_type=normalize_employment_type(employment_raw),
            employment_type_raw=clean_text(employment_raw, 200),
            workplace_type=normalize_workplace_type(workplace_raw, location),
            location=location,
            city=city,
            country=country,
            salary_min=salary_min,
            salary_max=salary_max,
            salary_currency=currency,
            salary_period=period,
            experience_min_years=_safe_int(v5.get("min_industry_and_role_yoe")),
            seniority_level=seniority,
            department=clean_text(v5.get("job_category"), 200),
            required_skills=required_skills,
            posted_at=parse_datetime(v5.get("estimated_publish_date")),
            last_updated_at=parse_datetime(v5.get("estimated_publish_date")),
        )
        return enrich_from_description(job).finalize()

    @staticmethod
    def _compensation(
        v5: dict[str, Any],
    ) -> tuple[Optional[Any], Optional[Any], Optional[str], Optional[str]]:
        currency = normalize_currency(v5.get("listed_compensation_currency"))
        period_raw = v5.get("listed_compensation_frequency")
        for frequency in ("yearly", "monthly", "bi_weekly", "weekly", "daily", "hourly"):
            low = v5.get(f"{frequency}_min_compensation")
            high = v5.get(f"{frequency}_max_compensation")
            if low is not None or high is not None:
                period_map = {
                    "yearly": "year", "monthly": "month", "bi_weekly": "week",
                    "weekly": "week", "daily": "day", "hourly": "hour",
                }
                return to_decimal(low), to_decimal(high), currency, period_map.get(frequency)
        return None, None, None, None
