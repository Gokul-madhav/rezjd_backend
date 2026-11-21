"""Polite, SSRF-safe page fetching for career-website collection.

* Only http(s) URLs whose host resolves exclusively to public IP addresses
  (blocks localhost, private, link-local, reserved and metadata ranges).
* Redirects are followed manually (max 5) and every hop is re-validated.
* robots.txt is honoured for our User-Agent (including Crawl-delay, capped).
* Blocked responses (401/403/429, CAPTCHA pages) stop collection — they are
  reported, never worked around.
* Response size and time are bounded.
"""
from __future__ import annotations

import ipaddress
import logging
import socket
import time
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib import robotparser
from urllib.parse import urljoin, urlsplit

import httpx

from app import config

logger = logging.getLogger(__name__)

MAX_HTML_BYTES = 3 * 1024 * 1024
MAX_REDIRECTS = 5
MAX_CRAWL_DELAY = 10.0

# Sites whose terms prohibit automated collection. Never fetched.
BLOCKED_DOMAINS = (
    "linkedin.com", "indeed.com", "indeed.co.in", "indeed.co.uk", "naukri.com",
    "glassdoor.com", "glassdoor.co.in", "monster.com", "monsterindia.com",
    "foundit.in", "shine.com", "timesjobs.com", "ziprecruiter.com", "angel.co",
    "wellfound.com", "instahyre.com", "iimjobs.com", "hirist.com", "apna.co",
)

def bot_challenge(response: httpx.Response) -> Optional[str]:
    """Name of the anti-bot challenge a response represents, if any."""
    headers = {k.lower(): v.lower() for k, v in response.headers.items()}
    if headers.get("x-amzn-waf-action") in ("challenge", "captcha", "block"):
        return "AWS WAF bot challenge"
    if headers.get("cf-mitigated") == "challenge":
        return "Cloudflare bot challenge"
    if "x-datadome" in headers or "datadome" in headers.get("server", ""):
        if response.status_code in (202, 403):
            return "DataDome bot protection"
    if headers.get("x-px-block") or "perimeterx" in headers.get("server", ""):
        return "PerimeterX bot protection"
    if response.status_code == 202 and not response.content:
        return "empty 202 bot-check response"
    return None


_CAPTCHA_MARKERS = ("g-recaptcha", "h-captcha", "cf-challenge", "cf_chl_", "captcha-delivery",
                    "px-captcha", "are you a robot", "verify you are human")


class FetchBlocked(RuntimeError):
    """The site refused or disallowed access. Message is safe to show admins.

    Carries a ``failure_class`` (derived from the message when not given) so
    the ingestion circuit breaker can tell a bot challenge from a timeout.
    """

    def __init__(self, message: str, failure_class=None):
        super().__init__(message)
        from app.services.jobs.failure_classifier import classify_message

        self.failure_class = failure_class or classify_message(message)


class UnsafeURL(ValueError):
    """URL is not an allowed public http(s) address."""


_BLOCKED_BRANDS = {"linkedin", "indeed", "naukri", "glassdoor", "monster", "ziprecruiter"}


def is_blocked_domain(url: str) -> Optional[str]:
    """Return the matched restricted site, if the URL belongs to one."""
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    for domain in BLOCKED_DOMAINS:
        if host == domain or host.endswith("." + domain):
            return domain
    # Country variants such as in.indeed.com, indeed.de, linkedin.cn.
    for label in host.split(".")[:-1]:
        if label in _BLOCKED_BRANDS:
            return label
    return None


def _resolve(host: str) -> list[str]:
    return list({info[4][0] for info in socket.getaddrinfo(host, None)})


# Tests replace this to avoid real DNS.
resolver: Callable[[str], list[str]] = _resolve


def validate_public_url(url: str) -> str:
    if not isinstance(url, str) or len(url) > 1000:
        raise UnsafeURL("Enter a valid http(s) URL.")
    url = url.strip()
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise UnsafeURL("Only http(s) URLs are allowed.")
    if parts.username or parts.password:
        raise UnsafeURL("URLs with credentials are not allowed.")
    if parts.port not in (None, 80, 443):
        raise UnsafeURL("Only standard ports (80/443) are allowed.")
    host = parts.hostname.lower()
    if host in ("localhost",) or host.endswith((".local", ".internal", ".localhost")):
        raise UnsafeURL("Internal hosts are not allowed.")
    blocked = is_blocked_domain(url)
    if blocked:
        raise UnsafeURL(
            f"{blocked} does not permit automated collection of job listings, so RezJd will not fetch it."
        )
    try:
        ipaddress.ip_address(host.strip("[]"))
        addresses = [host.strip("[]")]  # literal IP: validate it directly
    except ValueError:
        addresses = None
    try:
        addresses = addresses or resolver(host)
    except (socket.gaierror, UnicodeError) as exc:
        raise UnsafeURL("The website address could not be resolved.") from exc
    if not addresses:
        raise UnsafeURL("The website address could not be resolved.")
    for raw in addresses:
        ip = ipaddress.ip_address(raw.split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise UnsafeURL("The website resolves to a private or reserved address.")
    return url


def _client(client: Optional[httpx.Client]) -> tuple[httpx.Client, bool]:
    if client is not None:
        return client, False
    return httpx.Client(
        timeout=config.JOB_INGESTION_TIMEOUT_SECONDS,
        headers={
            "User-Agent": config.JOB_INGESTION_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.5",
            "Accept-Language": "en",
        },
        follow_redirects=False,
    ), True


@dataclass
class Page:
    url: str
    status: int
    text: str
    content_type: str


def fetch(url: str, *, client: Optional[httpx.Client] = None, accept_json: bool = False) -> Page:
    """GET a public URL with re-validated redirects. Raises FetchBlocked / UnsafeURL."""
    http, owns = _client(client)
    try:
        current = validate_public_url(url)
        for _ in range(MAX_REDIRECTS + 1):
            try:
                response = http.get(current, follow_redirects=False)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise FetchBlocked(f"Could not connect ({type(exc).__name__}).") from exc
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                if not location:
                    raise FetchBlocked("Redirect without a location.")
                current = validate_public_url(urljoin(current, location))
                continue
            challenge = bot_challenge(response)
            if challenge:
                host = urlsplit(current).hostname
                raise FetchBlocked(
                    f"{host} answered with an {challenge} that only a real browser can pass. "
                    "RezJd does not bypass anti-bot protection, so this site cannot be collected automatically."
                )
            if response.status_code in (401, 403):
                raise FetchBlocked(f"The site refused access (HTTP {response.status_code}).")
            if response.status_code == 429:
                raise FetchBlocked("The site is rate-limiting requests (HTTP 429); try later.")
            if response.status_code >= 400:
                raise FetchBlocked(f"HTTP {response.status_code}.")
            if len(response.content) > MAX_HTML_BYTES:
                raise FetchBlocked("Page is too large.")
            ctype = response.headers.get("Content-Type", "")
            text = response.text
            if not accept_json and "html" in ctype.lower():
                low = text[:200_000].lower()
                if any(marker in low for marker in _CAPTCHA_MARKERS):
                    raise FetchBlocked("The site shows a CAPTCHA / bot check; RezJd does not bypass these.")
            return Page(url=str(response.url) if response.url else current, status=response.status_code,
                        text=text, content_type=ctype)
        raise FetchBlocked("Too many redirects.")
    finally:
        if owns:
            http.close()


@dataclass
class RobotsPolicy:
    """robots.txt rules for one host (cached for a crawl)."""

    parser: Optional[robotparser.RobotFileParser]
    crawl_delay: float = 0.0
    note: str = ""

    def allowed(self, url: str) -> bool:
        if self.parser is None:
            return True
        return self.parser.can_fetch(config.JOB_INGESTION_USER_AGENT.split("/")[0], url)


def load_robots(url: str, *, client: Optional[httpx.Client] = None) -> RobotsPolicy:
    parts = urlsplit(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    try:
        page = fetch(robots_url, client=client, accept_json=True)
    except FetchBlocked as exc:
        text = str(exc)
        if "401" in text or "403" in text:
            # RFC 9309: an inaccessible robots.txt (4xx other than 404-ish) is
            # treated conservatively as "disallow all" for authorization errors.
            parser = robotparser.RobotFileParser()
            parser.parse(["User-agent: *", "Disallow: /"])
            return RobotsPolicy(parser, note="robots.txt is access-restricted; treating site as disallowed.")
        return RobotsPolicy(None, note="No robots.txt found; collection allowed.")
    parser = robotparser.RobotFileParser()
    parser.parse(page.text.splitlines())
    agent = config.JOB_INGESTION_USER_AGENT.split("/")[0]
    delay = parser.crawl_delay(agent) or parser.crawl_delay("*") or 0
    return RobotsPolicy(parser, crawl_delay=min(float(delay), MAX_CRAWL_DELAY))


@dataclass
class PoliteCrawler:
    """Fetches pages from one host, honouring robots.txt and a minimum delay."""

    client: Optional[httpx.Client] = None
    min_delay: float = field(default_factory=lambda: config.CAREER_CRAWL_DELAY_SECONDS)
    sleep: Callable[[float], None] = time.sleep
    _robots: dict[str, RobotsPolicy] = field(default_factory=dict)
    _last: float = 0.0
    pages_fetched: int = 0

    def robots_for(self, url: str) -> RobotsPolicy:
        host = urlsplit(url).netloc.lower()
        if host not in self._robots:
            self._robots[host] = load_robots(url, client=self.client)
        return self._robots[host]

    def get(self, url: str) -> Page:
        policy = self.robots_for(url)
        if not policy.allowed(url):
            raise FetchBlocked("robots.txt disallows this page for automated collection.")
        delay = max(self.min_delay, policy.crawl_delay)
        if self.pages_fetched and delay > 0:
            wait = delay - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
        page = fetch(url, client=self.client)
        self._last = time.monotonic()
        self.pages_fetched += 1
        return page
