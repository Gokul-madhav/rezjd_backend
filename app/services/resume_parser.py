"""Rule-based resume parser (no AI calls).

Turns extracted resume text into structured Career Workspace data:
profile/contact details, experience, education, projects, skills, plus
certifications, awards and languages.  Output dates are ``YYYY-MM`` strings.

Heuristic by nature: anything it cannot confidently parse is left out rather
than guessed, and the merge step validates every record again.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Iterable, Optional

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_YEAR = r"(?:19|20)\d{2}"
_DATE = rf"(?:{_MONTH}\.?,?\s*'?{_YEAR}|(?:0?[1-9]|1[0-2])[/.\-]{_YEAR}|{_YEAR})"
_PRESENT = r"(?:present|current|now|ongoing|till\s+date|to\s+date|date)"
_RANGE_RE = re.compile(
    rf"(?P<start>{_DATE})\s*(?:-|–|—|to|until|till)\s*(?P<end>{_DATE}|{_PRESENT})",
    re.IGNORECASE,
)
_SINGLE_DATE_RE = re.compile(rf"(?<![\d/])(?:{_DATE})(?![\d/])", re.IGNORECASE)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE_RE = re.compile(r"(?<!\w)(\+?\d[\d\s().-]{7,}\d)(?!\w)")
_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|in|io|dev|me|org|net|app|co|ai|xyz|tech)"
    r"(?:/[^\s|,;)]*)?",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*(?:\(cid:\d+\)|[-•*▪●◦‣·►■□➢✓✔❖–]|\d{1,2}[.)])\s*")
_LOCATION_RE = re.compile(r"^[A-Z][A-Za-z .'-]{1,40},\s*[A-Z][A-Za-z .'-]{1,40}$")
_REMOTE_RE = re.compile(r"^(?:remote|hybrid|on-?site|work from home|wfh)$", re.IGNORECASE)
_SPLIT_RE = re.compile(r"\s*(?:\||•|·|\u2013|\u2014|\s-\s|,|\t|\s{2,}|\bat\b|@)\s*")

_TITLE_RE = re.compile(
    r"\b(?:engineer|developer|manager|intern|internship|analyst|consultant|designer|"
    r"lead|architect|scientist|specialist|officer|associate|director|executive|"
    r"administrator|assistant|coordinator|head|president|founder|co-founder|trainee|"
    r"programmer|tester|sde|devops|technician|representative|accountant|teacher|"
    r"lecturer|professor|researcher|editor|writer|strategist|owner|partner|volunteer|"
    r"fellow|apprentice|mentor|instructor|supervisor|cto|ceo|cfo|vp)s?\b",
    re.IGNORECASE,
)
_EMPLOYMENT_RE = re.compile(
    r"\b(full[- ]?time|part[- ]?time|internship|intern|contract|freelance|temporary|apprenticeship)\b",
    re.IGNORECASE,
)
_INSTITUTION_RE = re.compile(
    r"(universit|college|institute|school|academy|\biit\b|\bnit\b|\biiit\b|\bbits\b|"
    r"polytechnic|vidyalaya|vidyapeeth|campus)",
    re.IGNORECASE,
)
_DEGREE_RE = re.compile(
    r"\b(?:b\.?\s?tech|m\.?\s?tech|b\.?\s?e\.?(?=\s|$|,)|m\.?\s?e\.?(?=\s|$|,)|b\.?\s?sc|"
    r"m\.?\s?sc|b\.?\s?com|m\.?\s?com|b\.?\s?a\.?(?=\s|$|,)|m\.?\s?a\.?(?=\s|$|,)|bca|mca|"
    r"mba|bba|pgdm|ph\.?\s?d|bachelor(?:'?s)?(?:\s+of\s+[a-z]+)?|master(?:'?s)?(?:\s+of\s+[a-z]+)?|"
    r"diploma|doctorate|associate(?:'?s)?\s+degree|high school|senior secondary|secondary|"
    r"hsc|ssc|class\s+(?:x|xii|10|12)(?:th)?|10th|12th|intermediate)",
    re.IGNORECASE,
)
_GRADE_RE = re.compile(
    r"(?:cgpa|gpa|cpi|sgpa|percentage|grade|score|marks)\s*[:\-]?\s*\d+(?:\.\d+)?"
    r"(?:\s*/\s*\d+(?:\.\d+)?)?\s*%?|\b\d{2}(?:\.\d+)?\s*%",
    re.IGNORECASE,
)
_TECH_LINE_RE = re.compile(
    r"^(?:tech(?:nologies|nology)?(?:\s+stack)?|stack|tools(?:\s+used)?|built\s+with|skills\s+used)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_YEARS_RE = re.compile(r"(\d{1,2}(?:\.\d)?)\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)

_SECTIONS: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "professional summary", "profile", "profile summary", "objective",
                "career objective", "about", "about me", "career summary", "overview"),
    "experience": ("experience", "work experience", "professional experience", "employment",
                   "employment history", "work history", "internships", "internship",
                   "internship experience", "career history", "relevant experience"),
    "education": ("education", "academics", "academic background", "qualifications",
                  "educational qualifications", "academic qualifications", "education details"),
    "projects": ("projects", "personal projects", "academic projects", "key projects",
                 "selected projects", "project experience", "project"),
    "skills": ("skills", "technical skills", "key skills", "core skills", "core competencies",
               "competencies", "technologies", "tech stack", "tools", "skills & tools",
               "skills and tools", "areas of expertise", "expertise", "it skills"),
    "certifications": ("certifications", "certification", "certificates", "licenses",
                       "licenses & certifications", "courses", "training"),
    "awards": ("awards", "achievements", "honors", "honours", "accomplishments",
               "awards & achievements", "awards and achievements"),
    "languages": ("languages", "languages known", "language"),
    "interests": ("interests", "hobbies", "hobbies & interests", "extracurricular activities",
                  "extra-curricular activities", "activities"),
}
_HEADING_LOOKUP = {alias: key for key, aliases in _SECTIONS.items() for alias in aliases}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clean(value: Optional[str]) -> str:
    return re.sub(r"\s+", " ", value or "").strip(" \t|•·,;:-–—")


def _heading_key(line: str, current: Optional[str] = None) -> tuple[Optional[str], str]:
    """Return (section, inline content) when ``line`` is a section heading.

    ``Heading: content`` lines are not treated as headings inside the skills
    section, where ``Languages: Java, Go`` is a skill category.
    """
    head, sep, rest = line.partition(":")
    allow_inline = bool(sep) and current != "skills"
    for candidate, inline in ((line, ""), (head, rest) if allow_inline else (None, "")):
        if candidate is None:
            continue
        norm = re.sub(r"[^a-z& ]+", " ", candidate.lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        if norm and len(norm.split()) <= 5 and norm in _HEADING_LOOKUP:
            return _HEADING_LOOKUP[norm], inline.strip()
    return None, ""


def _parse_date(text: Optional[str], *, end: bool = False) -> Optional[str]:
    if not text:
        return None
    t = text.strip().lower().replace("'", "")
    if re.fullmatch(_PRESENT, t, re.IGNORECASE):
        return None
    year_match = re.search(_YEAR, t)
    if not year_match:
        return None
    year = int(year_match.group(0))
    month = None
    month_match = re.match(r"([a-z]{3})", t)
    if month_match and month_match.group(1) in _MONTHS:
        month = _MONTHS[month_match.group(1)]
    else:
        numeric = re.match(r"(\d{1,2})[/.\-]", t)
        if numeric and 1 <= int(numeric.group(1)) <= 12:
            month = int(numeric.group(1))
    return f"{year:04d}-{(month or 1):02d}"


def _find_dates(text: str) -> tuple[Optional[str], Optional[str], bool, bool]:
    """Return (start, end, is_current, found) for the first date range in text."""
    match = _RANGE_RE.search(text)
    if match:
        end_raw = match.group("end")
        is_current = bool(re.fullmatch(_PRESENT, end_raw.strip(), re.IGNORECASE))
        return _parse_date(match.group("start")), _parse_date(end_raw), is_current, True
    singles = _SINGLE_DATE_RE.findall(text)
    if singles:
        return None, _parse_date(singles[-1]), False, True
    return None, None, False, False


def _strip_dates(text: str) -> str:
    text = _RANGE_RE.sub(" ", text)
    text = _SINGLE_DATE_RE.sub(" ", text)
    text = re.sub(r"\(\s*\)|\[\s*\]", " ", text)
    return text


def _split_parts(lines: Iterable[str]) -> list[str]:
    parts: list[str] = []
    for line in lines:
        for part in _SPLIT_RE.split(_strip_dates(line)):
            part = _clean(part.strip("()[]"))
            if part and re.search(r"[A-Za-z]", part):
                parts.append(part)
    return parts


def _strip_bullet(line: str) -> tuple[bool, str]:
    match = _BULLET_RE.match(line)
    if match and match.end() < len(line):
        return True, line[match.end():].strip()
    return False, line.strip()


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Sectioning and entry segmentation
# ---------------------------------------------------------------------------
def _split_sections(text: str) -> tuple[list[str], dict[str, list[str]]]:
    header: list[str] = []
    sections: dict[str, list[str]] = {}
    current: Optional[str] = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        key, inline = _heading_key(line, current)
        if key:
            current = key
            sections.setdefault(key, [])
            if inline:
                sections[key].append(inline)
            continue
        if current is None:
            header.append(line)
        else:
            sections[current].append(line)
    return header, sections


def _segment(lines: list[str]) -> list[dict]:
    """Group section lines into entries of header lines + bullets."""
    entries: list[dict] = []
    cur: Optional[dict] = None
    for raw in lines:
        is_bullet, text = _strip_bullet(raw)
        if not text:
            continue
        if is_bullet:
            if cur is None:
                cur = {"header": [], "bullets": [], "desc": [], "has_date": False}
                entries.append(cur)
            cur["bullets"].append(text)
            continue
        if cur and cur["bullets"] and text[:1].islower():
            cur["bullets"][-1] += " " + text
            continue
        if cur and (_TECH_LINE_RE.match(text) or _URL_RE.fullmatch(text)):
            cur["desc"].append(text)
            continue
        has_date = _find_dates(text)[3]
        if cur is None or cur["bullets"] or (has_date and cur["has_date"]):
            cur = {"header": [], "bullets": [], "desc": [], "has_date": False}
            entries.append(cur)
        elif cur["has_date"] and len(cur["header"]) >= 2 and not has_date:
            cur["desc"].append(text)
            continue
        cur["header"].append(text)
        cur["has_date"] = cur["has_date"] or has_date
    return [e for e in entries if e["header"] or e["bullets"]]


# ---------------------------------------------------------------------------
# Section parsers
# ---------------------------------------------------------------------------
def _parse_header(header: list[str], full_text: str, links: list[str]) -> dict:
    profile: dict = {}
    emails = _EMAIL_RE.findall(full_text)
    if emails:
        profile["email"] = emails[0]

    for line in header[:8]:
        for match in _PHONE_RE.finditer(line):
            digits = re.sub(r"\D", "", match.group(1))
            if 10 <= len(digits) <= 15:
                profile["phone"] = _clean(match.group(1))
                break
        if "phone" in profile:
            break

    urls = list(links) + [m.group(0) for m in _URL_RE.finditer(full_text)]
    for url in urls:
        low = url.lower()
        if low.startswith("mailto:") or "@" in low:
            continue
        if "linkedin.com" in low and "linkedin_url" not in profile:
            profile["linkedin_url"] = url
        elif "github.com" in low and "github_url" not in profile:
            profile["github_url"] = url.rstrip("/")
        elif (
            "portfolio_url" not in profile
            and "linkedin" not in low
            and "github" not in low
            and any(t in low for t in ("portfolio", ".dev", ".me", "vercel", "netlify", "about.me", "behance", "dribbble"))
        ):
            profile["portfolio_url"] = url

    def is_contact(segment: str) -> bool:
        return bool(
            _EMAIL_RE.search(segment)
            or _URL_RE.search(segment)
            or len(re.sub(r"\D", "", segment)) >= 7
        )

    for line in header[:6]:
        segments = [_clean(s) for s in re.split(r"\s*[|•·]\s*|\s{3,}", line) if _clean(s)]
        for segment in segments:
            if is_contact(segment):
                continue
            words = segment.split()
            if (
                "full_name" not in profile
                and 1 < len(words) <= 5
                and re.fullmatch(r"[A-Za-z][A-Za-z .'-]+", segment)
                and not _TITLE_RE.search(segment)
            ):
                profile["full_name"] = segment.title() if segment.isupper() else segment
            elif "location" not in profile and (_LOCATION_RE.match(segment) or _REMOTE_RE.match(segment)):
                profile["location"] = segment
            elif (
                "professional_title" not in profile
                and "full_name" in profile
                and len(words) <= 8
                and _TITLE_RE.search(segment)
            ):
                profile["professional_title"] = segment
    return profile


def _parse_experience(lines: list[str]) -> list[dict]:
    out: list[dict] = []
    for entry in _segment(lines):
        header_text = " | ".join(entry["header"])
        start, end, is_current, _ = _find_dates(header_text)
        parts = _split_parts(entry["header"])
        employment = _EMPLOYMENT_RE.search(header_text)
        employment_type = employment.group(1).lower() if employment else None
        parts = [p for p in parts if not _EMPLOYMENT_RE.fullmatch(p)]

        title = next((p for p in parts if _TITLE_RE.search(p)), None)
        rest = [p for p in parts if p is not title]
        location = next(
            (p for p in rest if _LOCATION_RE.match(p) or _REMOTE_RE.match(p)), None
        )
        rest = [p for p in rest if p is not location]
        company = rest[0] if rest else None
        if title is None and len(rest) >= 2:
            title, company = rest[1], rest[0]
            rest = rest[2:]
        else:
            rest = rest[1:]
        if location is None and rest and len(rest[0].split()) <= 3:
            location = rest[0]

        if not company or not title:
            continue
        out.append({
            "company_name": company,
            "job_title": title,
            "employment_type": employment_type,
            "location": location,
            "start_date": start,
            "end_date": None if is_current else end,
            "is_current": is_current,
            "description": " ".join(entry["desc"]) or None,
            "achievements": entry["bullets"],
        })
    return out


def _parse_education(lines: list[str]) -> list[dict]:
    out: list[dict] = []
    for entry in _segment(lines):
        all_lines = entry["header"] + entry["desc"] + entry["bullets"]
        text = " | ".join(all_lines)
        grade_match = _GRADE_RE.search(text)
        grade = _clean(grade_match.group(0)) if grade_match else None
        start, end, is_current, _ = _find_dates(text)
        parts = _split_parts(_GRADE_RE.sub(" ", line) for line in entry["header"])

        institution = next((p for p in parts if _INSTITUTION_RE.search(p)), None)
        degree_part = next((p for p in parts if _DEGREE_RE.search(p) and p is not institution), None)
        degree = field = None
        if degree_part:
            in_split = re.split(r"\s+in\s+", degree_part, maxsplit=1, flags=re.IGNORECASE)
            if len(in_split) == 2:
                degree, field = in_split[0], in_split[1]
            else:
                match = _DEGREE_RE.search(degree_part)
                degree = degree_part[: match.end()]
                field = degree_part[match.end():]
            degree, field = _clean(degree), _clean(field) or None
        if institution is None:
            others = [p for p in parts if p is not degree_part]
            institution = others[0] if others else None
        if field is None:
            leftovers = [p for p in parts if p not in (institution, degree_part)]
            if leftovers and not _LOCATION_RE.match(leftovers[0]) and len(leftovers[0].split()) <= 5:
                field = leftovers[0]
        if not institution:
            continue
        description = [b for b in entry["bullets"] if not _GRADE_RE.fullmatch(b.strip())]
        out.append({
            "institution": institution,
            "degree": degree,
            "field_of_study": field,
            "start_date": start,
            "end_date": None if is_current else end,
            "is_current": is_current,
            "grade": grade,
            "description": " ".join(description) or None,
        })
    return out


def _split_list(text: str) -> list[str]:
    items = re.split(r"\s*(?:,|;|\||•|·|\s/\s|\s{2,})\s*", text)
    return [_clean(i).strip(".") for i in items if _clean(i)]


def _parse_projects(lines: list[str]) -> list[dict]:
    out: list[dict] = []
    for entry in _segment(lines):
        if not entry["header"]:
            continue
        first = _strip_dates(entry["header"][0])
        technologies: list[str] = []
        paren = re.search(r"\(([^)]*)\)", first)
        if paren and ("," in paren.group(1) or len(paren.group(1).split()) <= 3):
            technologies.extend(_split_list(paren.group(1)))
            first = first.replace(paren.group(0), " ")

        name, description = first, None
        sep = re.search(r"\s+[-–—|:]\s+|:\s+|\s*\|\s*", first)
        if sep:
            name, description = first[: sep.start()], first[sep.end():]
        name = _clean(name)
        if not name:
            continue
        if description and "," in description:
            items = _split_list(description)
            if all(len(i.split()) <= 3 for i in items):
                technologies.extend(items)
                description = None

        achievements: list[str] = []
        desc_lines = [description] if description and _clean(description) else []
        for line in entry["header"][1:] + entry["desc"] + entry["bullets"]:
            tech = _TECH_LINE_RE.match(line)
            if tech:
                technologies.extend(_split_list(tech.group(1)))
            elif line in entry["bullets"]:
                achievements.append(line)
            elif not _URL_RE.fullmatch(line.strip()):
                desc_lines.append(line)

        text = " ".join(entry["header"] + entry["desc"] + entry["bullets"])
        repo = live = None
        for match in _URL_RE.finditer(text):
            url = match.group(0)
            if "github.com" in url.lower() or "gitlab.com" in url.lower():
                repo = repo or url
            elif "@" not in url:
                live = live or url
        start, end, is_current, _ = _find_dates(" ".join(entry["header"]))
        out.append({
            "name": name,
            "description": _clean(" ".join(_clean(d) for d in desc_lines)) or None,
            "technologies": _dedupe(t for t in technologies if len(t) <= 100),
            "role": None,
            "repository_url": repo,
            "live_demo_url": live,
            "start_date": start,
            "end_date": None if is_current else end,
            "is_current": is_current,
            "achievements": achievements,
        })
    return out


def _parse_skills(lines: list[str]) -> list[dict]:
    skills: list[dict] = []
    seen: set[str] = set()
    for raw in lines:
        _, line = _strip_bullet(raw)
        category = None
        head, sep, rest = line.partition(":")
        if sep and rest.strip() and len(head.split()) <= 4:
            category, line = _clean(head), rest
        for item in _split_list(line):
            if not (1 <= len(item) <= 50) or len(item.split()) > 5:
                continue
            if not re.search(r"[A-Za-z]", item):
                continue
            key = item.casefold()
            if key in seen:
                continue
            seen.add(key)
            skills.append({"name": item, "category": category})
    return skills


def _parse_simple_list(lines: list[str]) -> list[str]:
    items: list[str] = []
    for raw in lines:
        is_bullet, text = _strip_bullet(raw)
        if items and not is_bullet and text[:1].islower():
            items[-1] += " " + text
        elif text:
            items.append(_clean(text))
    return _dedupe(i for i in items if i)


def _years_of_experience(summary: Optional[str], experiences: list[dict]) -> Optional[float]:
    if summary:
        match = _YEARS_RE.search(summary)
        if match:
            return float(match.group(1))
    starts, ends = [], []
    today = date.today()
    for exp in experiences:
        if not exp.get("start_date"):
            continue
        starts.append(exp["start_date"])
        ends.append(exp["end_date"] or (today.strftime("%Y-%m") if exp["is_current"] else exp["start_date"]))
    if not starts:
        return None
    sy, sm = map(int, min(starts).split("-"))
    ey, em = map(int, max(ends).split("-"))
    months = (ey - sy) * 12 + (em - sm)
    return round(months / 12, 1) if months > 0 else None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_resume(text: str, links: Optional[list[str]] = None) -> dict:
    """Parse resume text into Career Workspace data without any AI call."""
    links = [l for l in (links or []) if isinstance(l, str)]
    header, sections = _split_sections(text or "")
    profile = _parse_header(header or (text or "").splitlines()[:6], text or "", links)

    summary_lines = sections.get("summary", [])
    summary = " ".join(_strip_bullet(l)[1] for l in summary_lines).strip() or None
    if summary:
        profile["professional_summary"] = summary

    experiences = _parse_experience(sections.get("experience", []))
    years = _years_of_experience(summary, experiences)
    if years is not None and 0 <= years <= 80:
        profile["years_of_experience"] = years

    if "professional_title" not in profile and experiences:
        current = next((e for e in experiences if e["is_current"]), None)
        if current:
            profile["professional_title"] = current["job_title"]

    return {
        "profile": profile,
        "experiences": experiences,
        "educations": _parse_education(sections.get("education", [])),
        "projects": _parse_projects(sections.get("projects", [])),
        "skills": _parse_skills(sections.get("skills", [])),
        "certifications": _parse_simple_list(sections.get("certifications", [])),
        "awards": _parse_simple_list(sections.get("awards", [])),
        "languages": [s["name"] for s in _parse_skills(sections.get("languages", []))],
        "interests": _parse_simple_list(sections.get("interests", [])),
        "links": _dedupe(links),
    }
