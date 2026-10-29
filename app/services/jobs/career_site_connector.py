"""Company career-website connector (admin-added URLs).

Strategy, in order of preference (most structured / most permitted first):

1. **ATS detection** — if the career page is hosted on or embeds a known ATS
   (Greenhouse, Lever, Ashby, SmartRecruiters), collect through that ATS's
   official public API instead of parsing HTML.
2. **BeautifulSoup scraping** of the career page and the same-site job pages
   it links to:
   a. schema.org JobPosting JSON-LD (structured data published for Google
      for Jobs), when present;
   b. otherwise the job page HTML itself (title, location, employment type,
      description), accepted only when the page clearly looks like a job
      posting.

Guard-rails: SSRF-safe fetching, robots.txt (incl. Crawl-delay), same-site
links only, bounded page count, minimum delay between requests, CAPTCHA /
403 / 429 stop collection. LinkedIn, Indeed, Naukri and similar job boards
are rejected outright.

Configuration:
    career_url      required  e.g. https://www.example.com/careers
    company_name    required  display name
    company_website optional
    max_pages       optional  1-50 (default CAREER_CRAWL_MAX_PAGES)
    stale_days      optional
"""
from __future__ import annotations

import html as html_lib
import json
import logging
import re
from typing import Any, Callable, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup, FeatureNotFound
from bs4.element import Tag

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
from app.services.jobs.greenhouse_connector import GreenhouseConnector
from app.services.jobs.http_client import ConnectorHTTPError, get_json
from app.services.jobs.lever_connector import LeverConnector
from app.services.jobs.normalization import (
    clean_text,
    country_from_code,
    normalize_currency,
    normalize_employment_type,
    normalize_salary_period,
    normalize_workplace_type,
    parse_datetime,
    parse_location,
    safe_url,
    to_decimal,
)
from app.services.jobs.browser_render import BrowserSession, BrowserUnavailable, browser_available
from app.services.jobs.safe_fetch import FetchBlocked, PoliteCrawler, UnsafeURL, validate_public_url

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ATS detection
# ---------------------------------------------------------------------------
_ATS_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("greenhouse", re.compile(r"(?:boards|job-boards)(?:\.eu)?\.greenhouse\.io/(?:embed/job_board(?:/js)?\?for=)?([a-z0-9_-]+)", re.I)),
    ("greenhouse", re.compile(r"boards-api\.greenhouse\.io/v1/boards/([a-z0-9_-]+)", re.I)),
    ("lever", re.compile(r"jobs\.(?:eu\.)?lever\.co/([a-z0-9_.-]+)", re.I)),
    ("ashby", re.compile(r"jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)", re.I)),
    ("smartrecruiters", re.compile(r"(?:careers|jobs)\.smartrecruiters\.com/([A-Za-z0-9_-]+)", re.I)),
]
_ATS_IGNORE = {"embed", "js", "api", "v1", "jobs", "job", "careers", "search"}


def detect_ats(url: str, page_html: str = "") -> Optional[tuple[str, str]]:
    """Return (provider, board identifier) if the URL or page references a known ATS."""
    for text in (url, page_html[:500_000]):
        for provider, pattern in _ATS_PATTERNS:
            for match in pattern.finditer(text or ""):
                ident = match.group(1).strip("/").split("/")[0]
                if ident and ident.lower() not in _ATS_IGNORE:
                    return provider, ident
    return None


# ---------------------------------------------------------------------------
# HTML parsing (BeautifulSoup)
# ---------------------------------------------------------------------------
def soup_of(page_html: str) -> BeautifulSoup:
    """Parse with lxml (fast, lenient); fall back to the stdlib parser."""
    try:
        return BeautifulSoup(page_html or "", "lxml")
    except FeatureNotFound:  # pragma: no cover - lxml missing
        return BeautifulSoup(page_html or "", "html.parser")


def _jsonld_blocks(soup: BeautifulSoup) -> list[str]:
    return [
        tag.string or tag.get_text()
        for tag in soup.find_all("script", attrs={"type": re.compile(r"^\s*application/ld\+json\s*$", re.I)})
    ]


def _walk_jsonld(node: Any, out: list[dict]) -> None:
    if isinstance(node, list):
        for item in node:
            _walk_jsonld(item, out)
    elif isinstance(node, dict):
        types = node.get("@type")
        types = types if isinstance(types, list) else [types]
        if any(isinstance(t, str) and t.lower() == "jobposting" for t in types):
            out.append(node)
        for key in ("@graph", "itemListElement", "item", "mainEntity", "hasPart"):
            if key in node:
                _walk_jsonld(node[key], out)


def extract_job_postings(page_html: str, soup: Optional[BeautifulSoup] = None) -> list[dict]:
    soup = soup if soup is not None else soup_of(page_html)
    postings: list[dict] = []
    for block in _jsonld_blocks(soup):
        text = block.strip().removeprefix("<!--").removesuffix("-->").strip()
        try:
            data = json.loads(text)
        except ValueError:
            try:
                data = json.loads(re.sub(r"[\x00-\x1f]", " ", text))
            except ValueError:
                continue
        _walk_jsonld(data, postings)
    return postings


_JOB_LINK_HINT = re.compile(
    r"/(?:jobs?|careers?|positions?|openings?|vacanc(?:y|ies)|opportunit(?:y|ies)|roles?|requisitions?)(?:/|-|$)", re.I
)
_SKIP_EXT = re.compile(r"\.(?:pdf|jpe?g|png|gif|svg|webp|zip|docx?|xlsx?|pptx?|mp4|css|js)(?:$|\?)", re.I)


def _same_site(a: str, b: str) -> bool:
    def base(host: str) -> str:
        parts = (host or "").lower().split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else host

    return base(urlsplit(a).hostname or "") == base(urlsplit(b).hostname or "")


def _brand(host: str) -> str:
    parts = (host or "").lower().split(".")
    return parts[-2] if len(parts) >= 2 else host


def _company_portal(link: str, page_url: str) -> bool:
    """A job portal on a sister domain, e.g. zoho.com -> careers.zohocorp.com.

    Requires a careers/jobs-style subdomain whose registrable name contains
    the page's brand name, so arbitrary third-party sites are never followed.
    """
    link_host = (urlsplit(link).hostname or "").lower()
    brand = _brand(urlsplit(page_url).hostname or "")
    return bool(
        len(brand) >= 3
        and _PORTAL_HOST.match(link_host)
        and brand in _brand(link_host)
    )


def extract_job_links(page_html: str, page_url: str, limit: int,
                      soup: Optional[BeautifulSoup] = None) -> list[str]:
    soup = soup if soup is not None else soup_of(page_html)
    # Honour <base href> when present.
    base_tag = soup.find("base", href=True)
    base_url = urljoin(page_url, base_tag["href"]) if base_tag else page_url
    seen: set[str] = set()
    out: list[str] = []
    for anchor in soup.find_all("a", href=True):
        rel = {r.lower() for r in (anchor.get("rel") or [])}
        if "nofollow" in rel:
            continue
        href = html_lib.unescape(str(anchor["href"]).strip())
        if href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        absolute = urljoin(base_url, href)
        parts = urlsplit(absolute)
        if parts.scheme not in ("http", "https") or _SKIP_EXT.search(parts.path):
            continue
        clean = urlunsplit((parts.scheme, parts.netloc.lower(), parts.path, parts.query, ""))
        if clean.rstrip("/") == page_url.rstrip("/") or clean in seen:
            continue
        if not (_same_site(clean, page_url) or _company_portal(clean, page_url)):
            continue
        if not _JOB_LINK_HINT.search(parts.path):
            continue
        # Require a deeper path than the listing page (likely a detail page).
        if len([p for p in parts.path.split("/") if p]) < 2:
            continue
        seen.add(clean)
        out.append(clean)
        if len(out) >= limit:
            break
    return out


_PORTAL_HOST = re.compile(r"^(?:careers?|jobs?|join|work|talent|apply|recruit(?:ing|ment)?)\.", re.I)
_PORTAL_PATH = re.compile(r"(?:search-?jobs|job-?search|jobs?/?$|careers?/?$|openings|positions|vacancies)", re.I)


def find_job_portal(soup: BeautifulSoup, page_url: str) -> Optional[str]:
    """Find a same-company job portal (e.g. careers.example.com) linked from a marketing page.

    Links may appear in anchors or inside inline JSON/scripts (JS-rendered pages).
    """
    page_host = (urlsplit(page_url).hostname or "").lower()
    candidates: list[str] = [str(a["href"]) for a in soup.find_all("a", href=True)]
    raw = str(soup)
    candidates += re.findall(r"https?:(?:\\?/){2}[A-Za-z0-9.-]+(?:\\?/[^\"'\s<>\\]*)?", raw)
    scored: dict[str, int] = {}
    for href in candidates:
        url = urljoin(page_url, html_lib.unescape(href.replace("\\/", "/")))
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme not in ("http", "https") or not host or host == page_host:
            continue
        if not (_same_site(url, page_url) or _company_portal(url, page_url)) or not _PORTAL_HOST.match(host):
            continue
        root = f"{parts.scheme}://{host}/"
        score = 2 if _PORTAL_PATH.search(parts.path) else 1
        scored[root] = max(scored.get(root, 0), score) + 1
    if not scored:
        return None
    return max(scored.items(), key=lambda kv: kv[1])[0]


# ---------------------------------------------------------------------------
# HTML job-detail extraction (pages without structured data)
# ---------------------------------------------------------------------------
_NOISE_TAGS = ("script", "style", "noscript", "template", "svg", "iframe", "form", "nav", "header",
               "footer", "aside", "button", "select", "input")
_JOB_SIGNALS = re.compile(
    r"\b(responsibilit(?:y|ies)|requirements?|qualifications?|what you(?:'|’)ll do|what we(?:'|’)re looking for|"
    r"about the role|about you|experience|skills|apply|job description|key duties|"
    r"job information|job details|job summary|job overview|role overview|who you are|what you(?:'|’)ll bring)\b",
    re.I,
)
_NOT_JOB_TITLE = re.compile(
    r"^(careers?|jobs?|join us|open (?:roles|positions)|work with us|life at|search|404|page not found|"
    r"all jobs|current openings|vacancies)\b",
    re.I,
)
_MIN_DESC_CHARS = 150
_LOCATION_CLASS = re.compile(r"location|job-?loc|city|office", re.I)
_TYPE_CLASS = re.compile(r"employment|job-?type|commitment|schedule", re.I)
_DESC_CLASS = re.compile(r"job[-_]?(description|details|content|body)|description|posting[-_]?(body|content)", re.I)
# Elements whose text is actually a job-detail block (e.g. "cw-jobdescription").
_DESC_CLASS_LOOSE = re.compile(r"jobdescription|jobdetails|job-desc|jd-|description", re.I)


def _meta(soup: BeautifulSoup, *names: str) -> Optional[str]:
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            return str(tag["content"]).strip()
    return None


def _first_text(soup: BeautifulSoup, pattern: re.Pattern, limit: int) -> Optional[str]:
    for tag in soup.find_all(attrs={"class": pattern}, limit=20):
        text = " ".join(tag.get_text(" ", strip=True).split())
        if text and len(text) <= limit:
            return text
    for tag in soup.find_all(attrs={"itemprop": pattern}, limit=10):
        text = " ".join(tag.get_text(" ", strip=True).split())
        if text and len(text) <= limit:
            return text
    return None


_HEADING_TAGS = ["h2", "h3", "h4", "h5", "strong", "b", "dt"]


def _section_signals(node: Tag) -> int:
    text = " | ".join(h.get_text(" ", strip=True) for h in node.find_all(_HEADING_TAGS, limit=60))
    return len({m.group(1).lower() for m in _JOB_SIGNALS.finditer(text)})


def _description_node(soup: BeautifulSoup) -> Optional[Tag]:
    """Pick the element most likely to hold the job description."""
    for attrs in ({"itemprop": "description"}, {"class": _DESC_CLASS}, {"id": _DESC_CLASS},
                  {"class": _DESC_CLASS_LOOSE}):
        # Several elements may match (e.g. a short "summary" and the real body):
        # take the one with the most text.
        best = max(soup.find_all(attrs=attrs, limit=30), key=lambda n: len(n.get_text(" ", strip=True)), default=None)
        if best is not None and len(best.get_text(" ", strip=True)) >= _MIN_DESC_CHARS:
            # Prefer a wrapper that also contains the section headings.
            parent = best.parent
            if isinstance(parent, Tag) and _section_signals(parent) > _section_signals(best) \
                    and len(parent.get_text(" ", strip=True)) < 20_000:
                return parent
            return best
    # Smallest container that holds the most job-section headings
    # ("Job Description", "Requirements", ...): works for unknown layouts.
    best_sig, best_node, best_len = 0, None, 0
    for node in soup.find_all(["div", "section", "article", "main"], limit=1500):
        signals = _section_signals(node)
        if signals < 2:
            continue
        length = len(node.get_text(" ", strip=True))
        if length < _MIN_DESC_CHARS:
            continue
        if signals > best_sig or (signals == best_sig and length < best_len):
            best_sig, best_node, best_len = signals, node, length
    if best_node is not None:
        return best_node
    for tag in ("main", "article"):
        node = soup.find(tag)
        if node and len(node.get_text(" ", strip=True)) >= _MIN_DESC_CHARS:
            return node
    # Largest text block among common containers.
    best, best_len = None, 0
    for node in soup.find_all(["div", "section"], limit=400):
        length = len(node.get_text(" ", strip=True))
        children = len(node.find_all(["div", "section"], recursive=False))
        if length > best_len and children <= 15:
            best, best_len = node, length
    return best if best_len >= _MIN_DESC_CHARS else None


def extract_html_job(page_html: str, page_url: str, company_name: str,
                     company_website: Optional[str], soup: Optional[BeautifulSoup] = None
                     ) -> Optional[NormalizedJob]:
    """Scrape a single job detail page with BeautifulSoup.

    Conservative: returns None unless the page has a plausible job title AND
    a description containing several job-posting signals.
    """
    soup = soup if soup is not None else soup_of(page_html)
    for tag in soup(list(_NOISE_TAGS)):
        tag.decompose()

    title = None
    h1 = soup.find("h1")
    if h1:
        title = " ".join(h1.get_text(" ", strip=True).split())
    if not title:
        title = _meta(soup, "og:title", "twitter:title")
    if title:
        # "Backend Engineer | Acme Careers" -> "Backend Engineer"
        title = re.split(r"\s+[|\u2013\u2014-]\s+", title)[0].strip()
    if not title or len(title) < 3 or len(title) > 150 or _NOT_JOB_TITLE.search(title):
        return None

    node = _description_node(soup)
    if node is None:
        return None
    # Job-posting sections must appear as headings / labels (e.g. "Requirements",
    # "Responsibilities"), not merely in prose, to avoid culture/blog pages.
    headings = " | ".join(
        h.get_text(" ", strip=True) for h in node.find_all(["h2", "h3", "h4", "h5", "strong", "b", "dt"], limit=60)
    )
    signals = {m.group(1).lower() for m in _JOB_SIGNALS.finditer(headings)}
    apply_cue = soup.find(["a", "button"], string=re.compile(r"\bapply\b", re.I)) is not None or \
        soup.find("a", href=re.compile(r"apply", re.I)) is not None
    if len(signals) < 2 and not (signals and apply_cue):
        return None

    description, description_text = html_fields(str(node))
    location = clean_text(_first_text(soup, _LOCATION_CLASS, 120), 300)
    employment_raw = clean_text(_first_text(soup, _TYPE_CLASS, 60), 200)
    city, country = parse_location(location)
    canonical = soup.find("link", rel="canonical", href=True)
    url = safe_url(urljoin(page_url, canonical["href"])) if canonical else None
    if not url or not _same_site(url, page_url):
        url = safe_url(page_url)
    if not url:
        return None
    job = NormalizedJob(
        external_id=url[:200],
        title=clean_text(title, 300),
        company_name=company_name,
        company_website=company_website,
        application_url=url,
        description=description,
        description_text=description_text,
        employment_type=normalize_employment_type(employment_raw),
        employment_type_raw=employment_raw,
        workplace_type=normalize_workplace_type(None, location or title),
        location=location,
        city=city,
        country=country,
        posted_at=parse_datetime(_meta(soup, "article:published_time", "datePosted")),
    )
    try:
        return enrich_from_description(job).finalize()
    except InvalidJobRecord:
        return None


# ---------------------------------------------------------------------------
# JobPosting -> NormalizedJob
# ---------------------------------------------------------------------------
def _text(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return _text(value.get("name") or value.get("value") or value.get("@value"))
    if isinstance(value, list) and value:
        return _text(value[0])
    return None


def _location(posting: dict) -> tuple[Optional[str], Optional[str], Optional[str]]:
    places = posting.get("jobLocation")
    places = places if isinstance(places, list) else [places] if places else []
    labels: list[str] = []
    city = country = None
    for place in places[:5]:
        if not isinstance(place, dict):
            continue
        addr = place.get("address") if isinstance(place.get("address"), dict) else {}
        locality = clean_text(_text(addr.get("addressLocality")), 120)
        region = clean_text(_text(addr.get("addressRegion")), 120)
        ctry = _text(addr.get("addressCountry"))
        ctry_name = country_from_code(ctry) or clean_text(ctry, 120)
        label = ", ".join(p for p in (locality, region, ctry_name) if p)
        if not label:
            label = clean_text(_text(place.get("name")) or _text(addr), 200) or ""
        if label:
            labels.append(label)
        city = city or locality
        country = country or ctry_name
    if not labels:
        req = posting.get("applicantLocationRequirements")
        name = _text(req)
        if name:
            labels.append(name)
            country = country or country_from_code(name) or clean_text(name, 120)
    location = "; ".join(dict.fromkeys(labels))[:300] or None
    if location and not (city or country):
        city, country = parse_location(location)
    return location, city, country


def _salary(posting: dict) -> tuple:
    base = posting.get("baseSalary") or posting.get("estimatedSalary")
    if isinstance(base, list):
        base = base[0] if base else None
    if not isinstance(base, dict):
        return None, None, None, None
    currency = normalize_currency(base.get("currency"))
    value = base.get("value")
    unit = None
    low = high = None
    if isinstance(value, dict):
        unit = value.get("unitText")
        low = to_decimal(value.get("minValue"))
        high = to_decimal(value.get("maxValue"))
        if low is None and high is None:
            low = high = to_decimal(value.get("value"))
    else:
        low = high = to_decimal(value)
    unit = unit or base.get("unitText")
    if low is None and high is None:
        return None, None, None, None
    return low, high, currency, normalize_salary_period(unit if isinstance(unit, str) else None)


def normalize_posting(posting: dict, page_url: str, company_name: str,
                      company_website: Optional[str]) -> NormalizedJob:
    title = clean_text(_text(posting.get("title")) or _text(posting.get("name")), 300)
    if not title:
        raise InvalidJobRecord("JobPosting without title.")
    url = safe_url(_text(posting.get("url")) or "") or safe_url(page_url)
    if url and not url.startswith("http"):
        url = None
    if not url:
        raise InvalidJobRecord("JobPosting without a valid URL.")
    identifier = posting.get("identifier")
    ext = _text(identifier) if identifier else None
    if isinstance(identifier, dict):
        ext = _text(identifier.get("value")) or ext
    external_id = clean_text(ext, 150) or url[:200]

    org = posting.get("hiringOrganization")
    company = company_name or clean_text(_text(org), 200)
    logo = safe_url(org.get("logo")) if isinstance(org, dict) and isinstance(org.get("logo"), str) else None
    location, city, country = _location(posting)
    description, description_text = html_fields(_text(posting.get("description")))
    employment = posting.get("employmentType")
    employment_raw = ", ".join(employment) if isinstance(employment, list) else _text(employment)
    remote_flag = "remote" if str(posting.get("jobLocationType") or "").upper() == "TELECOMMUTE" else None
    low, high, currency, period = _salary(posting)

    job = NormalizedJob(
        external_id=external_id,
        title=title,
        company_name=company,
        company_website=company_website,
        company_logo_url=logo,
        application_url=url,
        description=description,
        description_text=description_text,
        employment_type=normalize_employment_type(employment_raw),
        employment_type_raw=clean_text(employment_raw, 200),
        workplace_type=normalize_workplace_type(remote_flag, location),
        location=location,
        city=city,
        country=country,
        salary_min=low,
        salary_max=high,
        salary_currency=currency if (low or high) else None,
        salary_period=period,
        posted_at=parse_datetime(_text(posting.get("datePosted"))),
        application_deadline=parse_datetime(_text(posting.get("validThrough"))),
    )
    return enrich_from_description(job).finalize()


# ---------------------------------------------------------------------------
# Extra ATS public APIs used by detection
# ---------------------------------------------------------------------------
def _fetch_ashby(board: str, company: str, website: Optional[str], client) -> list[NormalizedJob]:
    data = get_json(f"https://api.ashbyhq.com/posting-api/job-board/{board}",
                    params={"includeCompensation": "true"}, client=client)
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), list):
        raise ConnectorFetchError("Unexpected Ashby response format.")
    out: list[NormalizedJob] = []
    for raw in data["jobs"][: app_config.JOB_INGESTION_MAX_JOBS_PER_SOURCE]:
        if not isinstance(raw, dict) or raw.get("isListed") is False:
            continue
        try:
            title = clean_text(raw.get("title"), 300)
            url = safe_url(raw.get("jobUrl")) or safe_url(raw.get("applyUrl"))
            if not (raw.get("id") and title and url):
                raise InvalidJobRecord("Ashby job without id/title/url.")
            location = clean_text(raw.get("location"), 300)
            city, country = parse_location(location)
            description, text = html_fields(raw.get("descriptionHtml"))
            job = NormalizedJob(
                external_id=str(raw["id"]), title=title, company_name=company, company_website=website,
                application_url=url, description=description, description_text=text,
                employment_type=normalize_employment_type(raw.get("employmentType")),
                employment_type_raw=clean_text(raw.get("employmentType"), 200),
                workplace_type=normalize_workplace_type(
                    raw.get("workplaceType") or ("remote" if raw.get("isRemote") else None), location),
                location=location, city=city, country=country,
                department=clean_text(raw.get("department") or raw.get("team"), 200),
                posted_at=parse_datetime(raw.get("publishedAt")),
            )
            out.append(enrich_from_description(job).finalize())
        except InvalidJobRecord:
            continue
    return out


def _fetch_smartrecruiters(company_id: str, company: str, website: Optional[str], client) -> list[NormalizedJob]:
    out: list[NormalizedJob] = []
    offset = 0
    while len(out) < app_config.JOB_INGESTION_MAX_JOBS_PER_SOURCE:
        data = get_json(f"https://api.smartrecruiters.com/v1/companies/{company_id}/postings",
                        params={"limit": 100, "offset": offset}, client=client)
        items = data.get("content") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ConnectorFetchError("Unexpected SmartRecruiters response format.")
        for raw in items:
            try:
                title = clean_text(raw.get("name"), 300)
                pid = raw.get("id")
                if not (pid and title):
                    raise InvalidJobRecord("SmartRecruiters posting without id/title.")
                url = f"https://jobs.smartrecruiters.com/{company_id}/{pid}"
                loc = raw.get("location") if isinstance(raw.get("location"), dict) else {}
                location = clean_text(", ".join(p for p in (loc.get("city"), loc.get("region"),
                                                            country_from_code(loc.get("country")) or loc.get("country")) if p), 300)
                remote = "remote" if loc.get("remote") else ("hybrid" if loc.get("hybrid") else None)
                emp = raw.get("typeOfEmployment") if isinstance(raw.get("typeOfEmployment"), dict) else {}
                job = NormalizedJob(
                    external_id=str(pid), title=title, company_name=company, company_website=website,
                    application_url=url, workplace_type=normalize_workplace_type(remote, location),
                    location=location, city=clean_text(loc.get("city"), 120),
                    country=country_from_code(loc.get("country")),
                    employment_type=normalize_employment_type(emp.get("label")),
                    employment_type_raw=clean_text(emp.get("label"), 200),
                    department=clean_text((raw.get("department") or {}).get("label"), 200)
                    if isinstance(raw.get("department"), dict) else None,
                    posted_at=parse_datetime(raw.get("releasedDate")),
                )
                out.append(enrich_from_description(job).finalize())
            except (InvalidJobRecord, AttributeError):
                continue
        total = data.get("totalFound") or 0
        offset += 100
        if len(items) < 100 or offset >= total:
            break
    return out


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------
class CareerSiteConnector(JobSourceConnector):
    provider = "career_site"
    source_type = "company_career_site"

    @property
    def default_stale_days(self) -> int:  # type: ignore[override]
        return app_config.JOB_STALE_DAYS_CAREER_SITE

    def validate_config(self, config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict):
            raise ConnectorConfigError("Configuration must be an object.")
        raw_url = str(config.get("career_url") or "").strip()
        if raw_url and not raw_url.lower().startswith(("http://", "https://")):
            raw_url = "https://" + raw_url
        if not safe_url(raw_url):
            raise ConnectorConfigError("career_url must be a valid http(s) URL.")
        try:
            validate_public_url(raw_url)
        except UnsafeURL as exc:
            raise ConnectorConfigError(str(exc)) from exc
        company = clean_text(config.get("company_name"), 200)
        if not company:
            raise ConnectorConfigError("company_name is required.")
        cleaned: dict[str, Any] = {"career_url": raw_url, "company_name": company}
        if config.get("company_website"):
            site = safe_url(config["company_website"])
            if not site:
                raise ConnectorConfigError("company_website must be an http(s) URL.")
            cleaned["company_website"] = site
        if config.get("max_pages") is not None:
            try:
                pages = int(config["max_pages"])
            except (TypeError, ValueError) as exc:
                raise ConnectorConfigError("max_pages must be an integer.") from exc
            if not 1 <= pages <= 50:
                raise ConnectorConfigError("max_pages must be between 1 and 50.")
            cleaned["max_pages"] = pages
        if config.get("stale_days") is not None:
            try:
                days = int(config["stale_days"])
            except (TypeError, ValueError) as exc:
                raise ConnectorConfigError("stale_days must be an integer.") from exc
            if not 1 <= days <= 365:
                raise ConnectorConfigError("stale_days must be between 1 and 365.")
            cleaned["stale_days"] = days
        for key in ("detected_ats", "detected_board", "last_strategy"):
            if isinstance(config.get(key), str) and config[key]:
                cleaned[key] = config[key][:100]
        return cleaned

    def endpoint(self, config: dict[str, Any]) -> str:
        return config["career_url"]

    # Records are already-normalized NormalizedJob instances.
    def fetch_jobs(self, config: dict[str, Any], *, client: Optional[httpx.Client] = None) -> list[Any]:
        return self.fetch_result(config, client=client).records

    def fetch_result(
        self, config: dict[str, Any], *, client: Optional[httpx.Client] = None,
        on_progress: Optional[Callable[[int, Optional[str]], None]] = None,
        on_batch: Optional[Callable[[list[Any]], None]] = None,
    ) -> FetchResult:
        result = collect_career_site(config, client=client)
        # An ATS API returns the full board; a capped page crawl may not.
        complete = result["strategy"].startswith("ats:") or result.get("crawl_complete", False)
        updates = {"last_strategy": result["strategy"]}
        if result.get("detected_ats"):
            updates.update(detected_ats=result["detected_ats"], detected_board=result["detected_board"])
        return FetchResult(result["jobs"], complete, result["notes"], updates)

    def normalize_job(self, raw: Any, config: dict[str, Any]) -> NormalizedJob:
        if isinstance(raw, NormalizedJob):
            return raw
        raise InvalidJobRecord("Unexpected career-site record.")


def collect_career_site(config: dict[str, Any], *, client: Optional[httpx.Client] = None,
                        crawler: Optional[PoliteCrawler] = None) -> dict[str, Any]:
    """Collect jobs for one career site. Returns {jobs, strategy, notes, pages}."""
    url = config["career_url"]
    company = config["company_name"]
    website = config.get("company_website")
    max_pages = config.get("max_pages") or app_config.CAREER_CRAWL_MAX_PAGES
    notes: list[str] = []
    crawler = crawler or PoliteCrawler(client=client)

    # 1) ATS referenced directly by the URL: no need to touch the company site.
    ats = detect_ats(url)
    page_html = ""
    if ats is None:
        try:
            page = crawler.get(url)
        except (FetchBlocked, UnsafeURL) as exc:
            raise ConnectorFetchError(f"Career page not collected: {exc}") from exc
        page_html = page.text
        url = page.url or url
        ats = detect_ats(url, page_html)

    if ats is not None:
        provider, board = ats
        notes.append(f"Detected {provider} job board '{board}'; used its official public API.")
        try:
            jobs = _jobs_from_ats(provider, board, company, website, client)
            return {"jobs": jobs, "strategy": f"ats:{provider}", "notes": notes, "pages": crawler.pages_fetched,
                    "detected_ats": provider, "detected_board": board}
        except (ConnectorFetchError, ConnectorHTTPError) as exc:
            notes.append(f"{provider} API failed ({exc}); falling back to scraping the page with BeautifulSoup.")
            if not page_html:
                try:
                    page_html = crawler.get(url).text
                except (FetchBlocked, UnsafeURL) as fexc:
                    raise ConnectorFetchError(f"Career page not collected: {fexc}") from fexc

    # 2) BeautifulSoup scraping of the listing page and linked same-site job
    #    pages: schema.org JobPosting first, then the HTML of detail pages.
    jobs: list[NormalizedJob] = []
    seen: set[str] = set()
    methods = {"jsonld": 0, "html": 0}

    def keep(job: NormalizedJob, method: str) -> None:
        key = job.external_id or job.application_url
        if key not in seen:
            seen.add(key)
            jobs.append(job)
            methods[method] += 1

    def add_from(html_text: str, page_url: str, *, detail: bool) -> None:
        soup = soup_of(html_text)
        postings = extract_job_postings(html_text, soup)
        for posting in postings:
            try:
                keep(normalize_posting(posting, page_url, company, website), "jsonld")
            except InvalidJobRecord:
                continue
        if detail and not postings:
            job = extract_html_job(html_text, page_url, company, website, soup)
            if job is not None:
                keep(job, "html")

    listing_soup = soup_of(page_html)
    add_from(page_html, url, detail=False)
    # Ask for one extra link so we can tell whether the cap truncated the crawl.
    links = extract_job_links(page_html, url, limit=max_pages, soup=listing_soup)
    blocked = 0
    crawl_complete = len(links) < max_pages
    for link in links:
        if crawler.pages_fetched >= max_pages:
            crawl_complete = False
            break
        try:
            detail = crawler.get(link)
        except UnsafeURL:
            continue
        except FetchBlocked as exc:
            blocked += 1
            crawl_complete = False
            notes.append(f"Stopped crawling: {exc}")
            break
        add_from(detail.text, detail.url or link, detail=True)

    if not jobs and not links:
        # Marketing pages often point to a separate job portal (e.g. careers.example.com).
        portal = find_job_portal(listing_soup, url)
        if portal:
            notes.append(f"The page links to a separate job portal ({portal}); trying it.")
            try:
                portal_page = crawler.get(portal)
            except FetchBlocked as exc:
                raise ConnectorFetchError(
                    f"The jobs on this page are loaded by JavaScript from {urlsplit(portal).hostname}, "
                    f"which blocks automated access: {exc}"
                ) from exc
            except UnsafeURL:
                portal_page = None
            if portal_page is not None:
                portal_soup = soup_of(portal_page.text)
                ats = detect_ats(portal_page.url or portal, portal_page.text)
                if ats is not None:
                    provider, board = ats
                    notes.append(f"Detected {provider} job board '{board}'; used its official public API.")
                    jobs = _jobs_from_ats(provider, board, company, website, client)
                    return {"jobs": jobs, "strategy": f"ats:{provider}", "notes": notes,
                            "pages": crawler.pages_fetched, "detected_ats": provider, "detected_board": board}
                add_from(portal_page.text, portal_page.url or portal, detail=False)
                for link in extract_job_links(portal_page.text, portal_page.url or portal,
                                              limit=max_pages, soup=portal_soup):
                    if crawler.pages_fetched >= max_pages:
                        break
                    try:
                        detail_page = crawler.get(link)
                    except UnsafeURL:
                        continue
                    except FetchBlocked as exc:
                        blocked += 1
                        notes.append(f"Stopped crawling: {exc}")
                        break
                    add_from(detail_page.text, detail_page.url or link, detail=True)
                crawl_complete = False

    rendered_pages = 0
    if not jobs and not blocked:
        # 3) Headless-browser fallback for JavaScript-built pages.
        render_result = _collect_with_browser(url, company, website, crawler, notes, keep, add_from)
        if isinstance(render_result, dict):
            return render_result  # ATS discovered after rendering
        rendered_pages = render_result
        if jobs:
            crawl_complete = False  # rendered crawls are bounded; never expire from them

    if not jobs:
        if blocked:
            stop = next((n for n in reversed(notes) if n.startswith("Stopped crawling: ")), "")
            raise ConnectorFetchError(
                "This career page shows no jobs in its HTML (they are loaded by JavaScript), and the job "
                "pages it links to are protected: " + stop.removeprefix("Stopped crawling: ")
            )
        notes.append(
            "No jobs found. The site may load jobs in a way RezJd cannot read, or use an ATS RezJd does not "
            "support yet. If it uses Greenhouse/Lever, add that board directly."
        )
    strategy = "html" if methods["html"] and not methods["jsonld"] else "jsonld"
    if methods["html"] and methods["jsonld"]:
        strategy = "jsonld+html"
    if rendered_pages and jobs:
        strategy = f"browser:{strategy}"
    notes.append(
        f"Collected {len(jobs)} job(s) from {crawler.pages_fetched + rendered_pages} page(s) with BeautifulSoup"
        f"{f' ({rendered_pages} rendered in a headless browser)' if rendered_pages else ''} "
        f"({methods['jsonld']} from structured data, {methods['html']} from page HTML)."
    )
    if not crawl_complete:
        notes.append("Crawl was partial (page limit or block); unseen jobs are not expired from this run.")
    return {"jobs": jobs, "strategy": strategy, "notes": notes, "pages": crawler.pages_fetched + rendered_pages,
            "crawl_complete": crawl_complete and bool(jobs)}


def _collect_with_browser(url, company, website, crawler, notes, keep, add_from):
    """Render the career page (and job pages it links to) in headless Chromium.

    Returns the number of pages rendered, or a full result dict when an ATS
    board is discovered in the rendered page.
    """
    if not browser_available():
        notes.append("Headless browser rendering is disabled or not installed; JavaScript-built pages are skipped.")
        return 0
    try:
        policy = crawler.robots_for(url)
        if not policy.allowed(url):
            notes.append("robots.txt disallows this page; not rendered.")
            return 0
    except (FetchBlocked, UnsafeURL):
        return 0

    max_pages = app_config.CAREER_BROWSER_MAX_PAGES
    try:
        session = BrowserSession()
    except BrowserUnavailable as exc:
        notes.append(str(exc))
        return 0
    with session:
        try:
            listing = session.render(url)
        except FetchBlocked as exc:
            raise ConnectorFetchError(
                f"The career page builds its job list with JavaScript, and rendering it was stopped: {exc}"
            ) from exc
        notes.append("No jobs in the server HTML; rendered the page in a headless browser (JavaScript enabled).")
        ats = detect_ats(listing.url, listing.html)
        if ats is not None:
            provider, board = ats
            notes.append(f"Detected {provider} job board '{board}' after rendering; used its official public API.")
            jobs = _jobs_from_ats(provider, board, company, website, crawler.client)
            return {"jobs": jobs, "strategy": f"ats:{provider}", "notes": notes,
                    "pages": crawler.pages_fetched + session.pages_rendered,
                    "detected_ats": provider, "detected_board": board}
        add_from(listing.html, listing.url, detail=False)
        soup = soup_of(listing.html)
        links = extract_job_links(listing.html, listing.url, limit=max_pages, soup=soup)
        for link in links:
            if session.pages_rendered >= max_pages:
                notes.append(f"Stopped after {max_pages} rendered pages (CAREER_BROWSER_MAX_PAGES).")
                break
            try:
                if not crawler.robots_for(link).allowed(link):
                    continue
                detail = session.render(link)
            except (FetchBlocked, UnsafeURL) as exc:
                notes.append(f"Stopped rendering: {exc}")
                break
            add_from(detail.html, detail.url, detail=True)
        return session.pages_rendered


def _jobs_from_ats(provider: str, board: str, company: str, website: Optional[str], client) -> list[NormalizedJob]:
    if provider == "greenhouse":
        conn = GreenhouseConnector()
        cfg = conn.validate_config({"board_token": board, "company_name": company,
                                    **({"company_website": website} if website else {})})
        return _normalize_all(conn, conn.fetch_jobs(cfg, client=client), cfg)
    if provider == "lever":
        conn = LeverConnector()
        cfg = conn.validate_config({"site": board, "company_name": company,
                                    **({"company_website": website} if website else {})})
        return _normalize_all(conn, conn.fetch_jobs(cfg, client=client), cfg)
    if provider == "ashby":
        return _fetch_ashby(board, company, website, client)
    if provider == "smartrecruiters":
        return _fetch_smartrecruiters(board, company, website, client)
    raise ConnectorFetchError(f"Unsupported ATS {provider}.")


def _normalize_all(conn: JobSourceConnector, raw: list, cfg: dict) -> list[NormalizedJob]:
    out = []
    for item in raw:
        try:
            out.append(conn.normalize_job(item, cfg))
        except InvalidJobRecord:
            continue
    return out
