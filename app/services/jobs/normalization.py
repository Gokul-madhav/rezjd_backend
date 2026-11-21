"""Shared normalization helpers used by every connector.

Rules (see docs/PHASE2_JOB_INTELLIGENCE.md):
* Missing stays missing (None), never 0/False.
* Salary only from structured provider fields — never parsed from prose.
* Workplace type is "remote" only when the source says so.
* HTML is sanitized with an allowlist before it is stored for display.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

# ---------------------------------------------------------------------------
# HTML sanitizing
# ---------------------------------------------------------------------------
_ALLOWED_TAGS = {
    "p", "br", "ul", "ol", "li", "strong", "b", "em", "i", "u", "h1", "h2", "h3",
    "h4", "h5", "h6", "blockquote", "a", "span", "div", "hr", "table", "thead",
    "tbody", "tr", "th", "td", "code", "pre", "sub", "sup",
}
_VOID_TAGS = {"br", "hr"}
_DROP_CONTENT_TAGS = {"script", "style", "iframe", "object", "embed", "noscript",
                      "template", "svg", "math", "form", "head", "title"}
_BLOCK_TAGS = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "tr",
               "blockquote", "hr", "ul", "ol", "table", "pre"}


class _Sanitizer(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.text: list[str] = []
        self._drop_depth = 0
        self._open: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if tag in _DROP_CONTENT_TAGS:
            self._drop_depth += 1
            return
        if self._drop_depth:
            return
        if tag in _BLOCK_TAGS:
            self.text.append("\n")
        if tag not in _ALLOWED_TAGS:
            return
        if tag == "a":
            href = next((v for k, v in attrs if k.lower() == "href" and v), None)
            safe = safe_url(href) if href else None
            if safe:
                self.out.append(
                    f'<a href="{html.escape(safe, quote=True)}" target="_blank" '
                    f'rel="noopener noreferrer nofollow">'
                )
            else:
                self.out.append("<a>")
        else:
            self.out.append(f"<{tag}>")
        if tag not in _VOID_TAGS:
            self._open.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if self._drop_depth:
            return
        if tag in _VOID_TAGS:
            self.out.append(f"<{tag}>")
            self.text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _DROP_CONTENT_TAGS:
            self._drop_depth = max(0, self._drop_depth - 1)
            return
        if self._drop_depth:
            return
        if tag in _BLOCK_TAGS:
            self.text.append("\n")
        if tag in _ALLOWED_TAGS and tag not in _VOID_TAGS and tag in self._open:
            while self._open:
                top = self._open.pop()
                self.out.append(f"</{top}>")
                if top == tag:
                    break

    def handle_data(self, data: str) -> None:
        if self._drop_depth:
            return
        self.out.append(html.escape(data, quote=False))
        self.text.append(data)

    def close(self) -> None:
        super().close()
        while self._open:
            self.out.append(f"</{self._open.pop()}>")


def sanitize_html(raw: Optional[str], *, max_chars: int = 200_000) -> tuple[Optional[str], Optional[str]]:
    """Return (sanitized_html, plain_text). Both None when input is empty.

    Handles double-escaped HTML (Greenhouse returns entity-escaped markup).
    """
    if not raw or not isinstance(raw, str):
        return None, None
    value = raw[: max_chars * 2]
    if "&lt;" in value and "<" not in value:
        value = html.unescape(value)
    parser = _Sanitizer()
    parser.feed(value)
    parser.close()
    clean = "".join(parser.out).strip()[:max_chars]
    text = html.unescape("".join(parser.text))
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()[:max_chars]
    return (clean or None), (text or None)


_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022\u25aa\u25cf\u2023\u2013]|\d{1,2}[.)])\s+")


def text_to_html(text: Optional[str], *, max_chars: int = 200_000) -> Optional[str]:
    """Rebuild simple, safe HTML from a plain-text description.

    Used when the original HTML is unavailable (e.g. a lost object-storage
    copy): blank lines become paragraphs, bullet-style lines become a list.
    Every piece of text is escaped, so the output is always safe to render.
    """
    if not text or not isinstance(text, str) or not text.strip():
        return None
    out: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()[:max_chars]):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        para: list[str] = []
        items: list[str] = []

        def flush_para() -> None:
            if para:
                out.append("<p>" + "<br>".join(html.escape(x) for x in para) + "</p>")
                para.clear()

        def flush_items() -> None:
            if items:
                out.append("<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in items) + "</ul>")
                items.clear()

        for line in lines:
            if _BULLET_RE.match(line):
                flush_para()
                items.append(_BULLET_RE.sub("", line, count=1))
            else:
                flush_items()
                para.append(line)
        flush_para()
        flush_items()
    return "".join(out) or None


# ---------------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------------
def safe_url(value: Any) -> Optional[str]:
    """Return a normalized http(s) URL, or None for anything else."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > 1000 or any(ch in value for ch in "\r\n\t <>\"'`"):
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    host = parts.hostname or ""
    if not host or "." not in host or host.startswith("."):
        return None
    if "@" in parts.netloc:
        return None
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/",
                       parts.query, ""))


_TRACKING_PARAMS = re.compile(r"^(?:utm_[a-z]+|gh_src|gh_jid|lever-source|source|ref|src)$", re.I)


def canonical_url(value: Optional[str]) -> Optional[str]:
    """URL used for duplicate detection: no tracking params, no trailing slash."""
    url = safe_url(value)
    if not url:
        return None
    parts = urlsplit(url)
    query = "&".join(
        p for p in parts.query.split("&")
        if p and not _TRACKING_PARAMS.match(p.split("=", 1)[0])
    )
    path = parts.path.rstrip("/") or "/"
    host = parts.netloc[4:] if parts.netloc.startswith("www.") else parts.netloc
    return urlunsplit(("https", host, path, query, ""))


# ---------------------------------------------------------------------------
# Keys and hashing
# ---------------------------------------------------------------------------
_COMPANY_SUFFIXES = re.compile(
    r"\b(inc|incorporated|llc|ltd|limited|corp|corporation|co|gmbh|plc|pvt|private|sa|ag|bv)\b\.?",
    re.I,
)


def normalize_key(value: Optional[str], *, company: bool = False) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold()
    if company:
        text = _COMPANY_SUFFIXES.sub(" ", text)
    text = re.sub(r"[^\w]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:300]


def content_hash(fields: dict[str, Any]) -> str:
    payload = json.dumps(fields, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
def parse_datetime(value: Any) -> Optional[datetime]:
    """ISO-8601 strings or epoch milliseconds -> aware UTC datetime."""
    if value is None or value == "":
        return None
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            seconds = value / 1000 if value > 10_000_000_000 else value
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        if isinstance(value, str):
            text = value.strip().replace("Z", "+00:00")
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None
    return None


# ---------------------------------------------------------------------------
# Employment / workplace
# ---------------------------------------------------------------------------
_EMPLOYMENT_PATTERNS = (
    ("internship", re.compile(r"\bintern(ship)?\b", re.I)),
    ("part_time", re.compile(r"\bpart[\s-]?time\b", re.I)),
    ("contract", re.compile(r"\b(contract(or)?|fixed[\s-]term|consultant)\b", re.I)),
    ("temporary", re.compile(r"\b(temp(orary)?|seasonal)\b", re.I)),
    ("freelance", re.compile(r"\bfreelance\b", re.I)),
    ("full_time", re.compile(r"\b(full[\s-]?time|permanent|regular)\b", re.I)),
)


def normalize_employment_type(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.replace("_", " ")  # schema.org uses FULL_TIME, PART_TIME, ...
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)  # Ashby uses FullTime
    for value, pattern in _EMPLOYMENT_PATTERNS:
        if pattern.search(text):
            return value
    return "other"


def normalize_workplace_type(explicit: Optional[str], location: Optional[str] = None) -> str:
    """Use the provider's explicit field; else only an explicit 'Remote'/'Hybrid' in location."""
    if isinstance(explicit, str):
        low = explicit.strip().lower().replace("-", "").replace(" ", "")
        if low in ("remote", "fullyremote"):
            return "remote"
        if low == "hybrid":
            return "hybrid"
        if low in ("onsite", "inoffice", "office"):
            return "onsite"
    if isinstance(location, str):
        if re.search(r"\bhybrid\b", location, re.I):
            return "hybrid"
        if re.search(r"\bremote\b", location, re.I):
            return "remote"
    return "unknown"


# ---------------------------------------------------------------------------
# Location
# ---------------------------------------------------------------------------
_COUNTRY_ALIASES = {
    "us": "United States", "usa": "United States", "united states": "United States",
    "united states of america": "United States", "uk": "United Kingdom",
    "united kingdom": "United Kingdom", "england": "United Kingdom", "india": "India",
    "canada": "Canada", "germany": "Germany", "france": "France", "spain": "Spain",
    "netherlands": "Netherlands", "ireland": "Ireland", "australia": "Australia",
    "singapore": "Singapore", "japan": "Japan", "brazil": "Brazil", "mexico": "Mexico",
    "poland": "Poland", "portugal": "Portugal", "italy": "Italy", "sweden": "Sweden",
    "switzerland": "Switzerland", "israel": "Israel", "uae": "United Arab Emirates",
    "united arab emirates": "United Arab Emirates", "denmark": "Denmark",
    "belgium": "Belgium", "austria": "Austria", "argentina": "Argentina",
    "colombia": "Colombia", "south korea": "South Korea", "new zealand": "New Zealand",
    "philippines": "Philippines", "romania": "Romania", "czech republic": "Czech Republic",
    "finland": "Finland", "norway": "Norway", "south africa": "South Africa",
}
_COUNTRY_CODES = {
    "US": "United States", "GB": "United Kingdom", "UK": "United Kingdom", "IN": "India",
    "CA": "Canada", "DE": "Germany", "FR": "France", "ES": "Spain", "NL": "Netherlands",
    "IE": "Ireland", "AU": "Australia", "SG": "Singapore", "JP": "Japan", "BR": "Brazil",
    "MX": "Mexico", "PL": "Poland", "PT": "Portugal", "IT": "Italy", "SE": "Sweden",
    "CH": "Switzerland", "IL": "Israel", "AE": "United Arab Emirates", "DK": "Denmark",
}
_US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV",
    "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN",
    "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
}
_US_STATE_NAMES = {
    "california", "new york", "texas", "washington", "massachusetts", "illinois",
    "colorado", "georgia", "florida", "oregon", "virginia", "north carolina",
    "pennsylvania", "new jersey", "utah", "arizona", "ohio", "michigan", "minnesota",
    "tennessee", "maryland", "missouri", "wisconsin", "connecticut",
}


def country_from_code(code: Optional[str]) -> Optional[str]:
    if not code or not isinstance(code, str):
        return None
    return _COUNTRY_CODES.get(code.strip().upper())


def parse_location(location: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Best-effort (city, country) from a single location string; None when unsure."""
    if not location or not isinstance(location, str):
        return None, None
    first = re.split(r"\s*(?:;|\||/| or )\s*", location.strip())[0]
    parts = [p.strip() for p in first.split(",") if p.strip()]
    parts = [p for p in parts if not re.fullmatch(r"(?i)remote|hybrid|anywhere|global|worldwide", p)]
    if not parts:
        return None, None
    country = None
    last = parts[-1]
    if last.casefold() in _COUNTRY_ALIASES:
        country = _COUNTRY_ALIASES[last.casefold()]
        parts = parts[:-1]
    elif last.upper() in _US_STATES and len(last) == 2:
        country = "United States"
    elif last.casefold() in _US_STATE_NAMES:
        country = "United States"
    city = parts[0] if parts else None
    if city and (city.casefold() in _COUNTRY_ALIASES or len(city) > 120):
        city = None
    return city, country


# ---------------------------------------------------------------------------
# Salary (structured inputs only)
# ---------------------------------------------------------------------------
def to_decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if number < 0 or number > Decimal("1e12"):
        return None
    return number.quantize(Decimal("0.01"))


def normalize_salary_period(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    low = raw.lower()
    for key, value in (("year", "year"), ("annual", "year"), ("month", "month"),
                       ("week", "week"), ("day", "day"), ("daily", "day"), ("hour", "hour")):
        if key in low:
            return value
    return None


def normalize_currency(raw: Optional[str]) -> Optional[str]:
    if isinstance(raw, str) and re.fullmatch(r"[A-Za-z]{3}", raw.strip()):
        return raw.strip().upper()
    return None


# ---------------------------------------------------------------------------
# Experience / seniority (conservative text rules)
# ---------------------------------------------------------------------------
_EXPERIENCE_RANGE = re.compile(
    r"\b(\d{1,2})\s*(?:-|–|to)\s*(\d{1,2})\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+\w+){0,3}?\s+experience",
    re.I,
)
_EXPERIENCE_MIN = re.compile(
    r"\b(?:at\s+least\s+|minimum\s+(?:of\s+)?)?(\d{1,2})\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+[\w/-]+){0,4}?\s+experience",
    re.I,
)


def extract_experience_years(text: Optional[str]) -> tuple[Optional[int], Optional[int]]:
    """Only explicit "N years ... experience" / "N-M years experience" phrases."""
    if not text:
        return None, None
    match = _EXPERIENCE_RANGE.search(text)
    if match:
        low, high = int(match.group(1)), int(match.group(2))
        if 0 <= low <= high <= 40:
            return low, high
    mins = [int(m.group(1)) for m in _EXPERIENCE_MIN.finditer(text) if int(m.group(1)) <= 40]
    if mins:
        return min(mins), None
    return None, None


_SENIORITY = (
    ("intern", re.compile(r"\bintern(ship)?\b", re.I)),
    ("executive", re.compile(r"\b(chief|cto|ceo|cfo|coo|vp|vice president|svp|evp)\b", re.I)),
    ("director", re.compile(r"\b(director|head of)\b", re.I)),
    ("principal", re.compile(r"\b(principal|distinguished|fellow)\b", re.I)),
    ("lead", re.compile(r"\b(lead|staff|manager)\b", re.I)),
    ("senior", re.compile(r"\b(senior|sr\.?|iii|iv)\b", re.I)),
    ("junior", re.compile(r"\b(junior|jr\.?|graduate|new grad|entry[\s-]level|associate)\b", re.I)),
    ("mid", re.compile(r"\b(mid[\s-]?level|ii)\b", re.I)),
)


def infer_seniority(title: Optional[str]) -> Optional[str]:
    """From the job title only; None when the title has no level signal."""
    if not title:
        return None
    for level, pattern in _SENIORITY:
        if pattern.search(title):
            return level
    return None


_EDUCATION = re.compile(
    r"(?:bachelor'?s|master'?s|ph\.?d|b\.?s\.?|m\.?s\.?|b\.?tech|m\.?tech|mba|degree)[^.\n]{0,160}",
    re.I,
)


def extract_education(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    match = _EDUCATION.search(text)
    return match.group(0).strip()[:500] if match else None


def clean_text(value: Any, limit: int) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"\s+", " ", html.unescape(value)).strip()
    return cleaned[:limit] or None
