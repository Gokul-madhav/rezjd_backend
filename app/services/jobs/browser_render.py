"""Optional headless-browser rendering for JavaScript-built career pages.

Used only as a fallback when BeautifulSoup finds no jobs in a page's server
HTML. Same rules as plain fetching:

* robots.txt is checked by the caller (PoliteCrawler) before rendering;
* every network request the browser makes (documents, XHR, scripts) is
  validated with ``validate_public_url`` — private/internal addresses and
  restricted job boards are aborted (SSRF-safe);
* images, fonts and media are not downloaded;
* anti-bot challenges / CAPTCHAs end collection — nothing is bypassed
  (no stealth plugins, no fingerprint spoofing, honest User-Agent);
* bounded time per page and per crawl.

Requires ``pip install playwright`` and ``python -m playwright install chromium``.
When unavailable, callers fall back to the BeautifulSoup-only result.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Optional

from app import config
from app.services.jobs.safe_fetch import (
    _CAPTCHA_MARKERS,
    FetchBlocked,
    UnsafeURL,
    validate_public_url,
)

logger = logging.getLogger(__name__)

_SKIP_RESOURCES = {"image", "media", "font"}
# Playwright's sync API is not thread-safe; serialize renders per process.
_render_lock = threading.Lock()


class BrowserUnavailable(RuntimeError):
    pass


def browser_available() -> bool:
    if not config.CAREER_BROWSER_RENDERING:
        return False
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class RenderedPage:
    url: str
    html: str


class BrowserSession:
    """One Chromium instance reused for a crawl; close() when done."""

    def __init__(self) -> None:
        if not browser_available():
            raise BrowserUnavailable(
                "Headless browser rendering is not available (set CAREER_BROWSER_RENDERING=true and run "
                "`python -m playwright install chromium`)."
            )
        from playwright.sync_api import sync_playwright

        _render_lock.acquire()
        try:
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
            self._context = self._browser.new_context(
                user_agent=config.JOB_INGESTION_USER_AGENT,
                java_script_enabled=True,
                service_workers="block",
                accept_downloads=False,
            )
            self._context.route("**/*", self._guard)
        except Exception as exc:
            _render_lock.release()
            raise BrowserUnavailable(f"Could not start the headless browser ({type(exc).__name__}).") from exc
        self.pages_rendered = 0
        self.challenge: Optional[str] = None

    def _guard(self, route) -> None:
        request = route.request
        if request.resource_type in _SKIP_RESOURCES:
            route.abort()
            return
        try:
            validate_public_url(request.url)
        except UnsafeURL:
            route.abort()
            return
        route.continue_()

    def render(self, url: str) -> RenderedPage:
        validate_public_url(url)
        timeout_ms = config.CAREER_BROWSER_TIMEOUT_SECONDS * 1000
        page = self._context.new_page()
        try:
            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            if response is not None:
                headers = {k.lower(): v.lower() for k, v in response.headers.items()}
                if headers.get("x-amzn-waf-action") in ("challenge", "captcha", "block"):
                    raise FetchBlocked("AWS WAF bot challenge; RezJd does not bypass anti-bot protection.")
                if headers.get("cf-mitigated") == "challenge":
                    raise FetchBlocked("Cloudflare bot challenge; RezJd does not bypass anti-bot protection.")
                if response.status in (401, 403):
                    raise FetchBlocked(f"The site refused access (HTTP {response.status}).")
                if response.status == 429:
                    raise FetchBlocked("The site is rate-limiting requests (HTTP 429); try later.")
                if response.status >= 400:
                    raise FetchBlocked(f"HTTP {response.status}.")
            # Let client-side code fetch and render the listings.
            try:
                page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 10_000))
            except Exception:
                pass
            page.wait_for_timeout(1000)
            html = page.content()
            low = html[:300_000].lower()
            if any(marker in low for marker in _CAPTCHA_MARKERS):
                raise FetchBlocked("The site shows a CAPTCHA / bot check; RezJd does not bypass these.")
            final_url = page.url
            validate_public_url(final_url)
            self.pages_rendered += 1
            return RenderedPage(url=final_url, html=html)
        except FetchBlocked:
            raise
        except UnsafeURL as exc:
            raise FetchBlocked(str(exc)) from exc
        except Exception as exc:
            raise FetchBlocked(f"Rendering failed ({type(exc).__name__}).") from exc
        finally:
            try:
                page.close()
            except Exception:
                pass

    def close(self) -> None:
        try:
            self._context.close()
            self._browser.close()
            self._pw.stop()
        except Exception:
            logger.debug("Browser shutdown error", exc_info=True)
        finally:
            _render_lock.release()

    def __enter__(self) -> "BrowserSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
