"""Put approved suggestions into the resume text, in code.

The model that typesets a resume must never decide *where* an approved change
goes: given only "add this to Projects" it guesses, and a point about one
project ends up under another one or under a job. So every addition names the
entry (job or project) it belongs to, ``apply_changes`` edits the resume text
before typesetting, and ``placement_problems`` checks the finished document.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from app.ai.fact_check import _content_words, _stem, _tex_plain
from app.services.jobs.skills_vocab import extract_skills
from app.services.resume_parser import _find_dates, _heading_key, _strip_bullet

ENTRY_SECTIONS = ("experience", "projects")
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.]*")
_FILLER = {"the", "and", "for", "of", "in", "at", "to", "a", "an", "with", "live", "project", "projects"}
_NAME_END = re.compile(r"\s*\|\s*|\s{3,}|\t")
_SECTION_ALIASES = {
    "summary": "summary", "profile": "summary", "objective": "summary",
    "skill": "skills", "experience": "experience", "internship": "experience",
    "project": "projects", "education": "education", "certification": "certifications",
    "achievement": "awards", "award": "awards", "publication": "publications",
}


@dataclass(frozen=True)
class Entry:
    """One job or project: its heading line and the lines it covers."""

    section: str
    title: str
    start: int
    end: int  # exclusive

    @property
    def name(self) -> str:
        return _NAME_END.split(self.title, maxsplit=1)[0].strip()


def _tokens(text: Optional[str]) -> set[str]:
    return {t.rstrip(".") for t in _TOKEN.findall((text or "").lower())} - _FILLER - {""}


def section_key(name: Optional[str]) -> str:
    low = (name or "").strip().lower()
    return next((key for word, key in _SECTION_ALIASES.items() if word in low), low)


# Headings the resume parser does not know; they still end the section above.
_OTHER_HEADING = re.compile(
    r"^(?:(?:selected|key|relevant|other|research|academic|technical)\s+)?"
    r"(publications?|papers|patents?|achievements?|awards?|honou?rs?|activities|leadership|volunteer\w*|"
    r"languages?|interests|hobbies|courses?|coursework|training|workshops?|conferences?|references|"
    r"extra-?curricular\w*|positions of responsibility)\b(?:\s*(?:&|and|,)\s*\w+){0,3}\s*:?$", re.I)


def _sections(lines: list[str]) -> list[tuple[str, int, int]]:
    """(section key, first content line, end) for every labelled section."""
    marks: list[tuple[str, int]] = []
    current: Optional[str] = None
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        key, inline = _heading_key(raw.strip(), current)
        if key:
            current = key
            marks.append((key, i if inline else i + 1))
        elif _OTHER_HEADING.match(raw.strip()):
            current = section_key(raw)
            marks.append((current, i + 1))
    return [
        (key, start, (marks[n + 1][1] - 1) if n + 1 < len(marks) else len(lines))
        for n, (key, start) in enumerate(marks)
    ]


def _bullets_end_with_period(lines: list[str]) -> bool:
    """Whether finished bullets here end in punctuation (tells wraps from headings)."""
    ends = [
        lines[i].rstrip().endswith((".", "!", "?"))
        for i in range(len(lines) - 1)
        if _strip_bullet(lines[i].strip())[0] and _strip_bullet(lines[i + 1].strip())[0]
    ]
    return bool(ends) and sum(ends) / len(ends) >= 0.6


def _is_wrapped(line: str, previous: str, period_style: bool) -> bool:
    """True when ``line`` continues the bullet above instead of starting an entry."""
    if line[:1].islower():
        return True
    if period_style:
        return not previous.rstrip().endswith((".", "!", "?"))
    looks_like_heading = "|" in line or _find_dates(line)[3] or re.search(r"\s[–—-]\s", line)
    return not looks_like_heading and len(line.split()) > 7


def resume_entries(resume_text: str) -> list[Entry]:
    lines = (resume_text or "").splitlines()
    period_style = _bullets_end_with_period(lines)
    entries: list[Entry] = []
    for key, start, end in _sections(lines):
        if key not in ENTRY_SECTIONS:
            continue
        heads: list[int] = []
        seen_bullet = False
        previous = ""
        for i in range(start, end):
            line = lines[i].strip()
            if not line:
                continue
            if _strip_bullet(line)[0]:
                seen_bullet = True
            elif not heads or (seen_bullet and not _is_wrapped(line, previous, period_style)):
                heads.append(i)
                seen_bullet = False
            previous = line
        for n, head in enumerate(heads):
            stop = heads[n + 1] if n + 1 < len(heads) else end
            title = lines[head].strip()
            if not _strip_bullet(title)[0]:
                entries.append(Entry(key, title[:300], head, stop))
    return entries


def resolve_entry(target: Optional[str], entries: Iterable[Entry]) -> Optional[Entry]:
    """The entry ``target`` names, or None when it is unknown or ambiguous."""
    wanted = _tokens(target)
    if not wanted:
        return None
    exact = [e for e in entries if e.title.casefold() == (target or "").strip().casefold()]
    if len(exact) == 1:
        return exact[0]
    scored = []
    for entry in entries:
        name = _tokens(entry.name)
        shared = len(wanted & _tokens(entry.title))
        scored.append((max(shared / len(wanted), len(wanted & name) / max(1, len(name))), shared, entry))
    scored.sort(key=lambda row: row[:2], reverse=True)
    if not scored or scored[0][0] < 0.6:
        return None
    if len(scored) > 1 and scored[1][:2] == scored[0][:2]:
        return None
    return scored[0][2]


def entry_named_in(text: str, entries: Iterable[Entry]) -> Optional[Entry]:
    """The one entry whose own name ("BrightCart", "Vakta") appears in ``text``."""
    said = set(re.findall(r"\b[A-Z][\w.&-]+", text or ""))
    entries = list(entries)
    names = [set(re.findall(r"\b[A-Z][\w.&-]+", e.title)) for e in entries]
    hits = [i for i, own in enumerate(names)
            if said & (own - set().union(*(n for j, n in enumerate(names) if j != i), set()))]
    return entries[hits[0]] if len(hits) == 1 else None


_AND_VERB = re.compile(r"(?:,|;)?\s(?:and|while|then)\s+(?:also\s+)?[a-z]+(?:ed|ilt|ran|set|cut|ade|rote|ought)\b")


def lines_to_fix(resume_text: str) -> list[tuple[str, str]]:
    """(bullet, fault) for job and project bullets that a strict reader would mark down."""
    lines = (resume_text or "").splitlines()
    found: list[tuple[str, str]] = []
    for entry in resume_entries(resume_text):
        bullets: list[str] = []
        for line in lines[entry.start + 1:entry.end]:
            marked, text = _strip_bullet(line.strip())
            if marked and text:
                bullets.append(text)
            elif bullets and line.strip():
                bullets[-1] += " " + line.strip()  # wrapped by PDF extraction
        for text in bullets:
            words = len(text.split())
            if words <= 13 and not re.search(r"\d", text) and len(extract_skills(text, limit=5)) == 0:
                found.append((text, "duty only, no fact"))
            elif words > 34 or (words > 24 and _AND_VERB.search(text)):
                found.append((text, "too long or two facts in one bullet"))
    return found


def split_line(text: str) -> Optional[str]:
    """A long bullet that strings several jobs together, one job per line. The words stay the same."""
    parts = [p.strip(" ,;.") for p in re.split(r"(?:,|;)?\s+and\s+(?:also\s+)?(?=[a-z]+(?:ed|ilt|ran|cut|ade|rote|ought)\b)", text)]
    if len(parts) < 2 or min(len(p.split()) for p in parts) < 5:
        return None
    return "\n".join(p[:1].upper() + p[1:] + "." for p in parts)


def only_internships(resume_text: str) -> bool:
    """The experience section has nothing but internships, and there are projects."""
    entries = resume_entries(resume_text)
    jobs = [e for e in entries if e.section == "experience"]
    return bool(jobs) and all(re.search(r"\b(?:intern|internship|trainee)\b", e.title, re.I) for e in jobs) and any(
        e.section == "projects" for e in entries)


_PLACEHOLDER = r"(?:LinkedIn|GitHub|Portfolio|Website|ORCID)"
_SEPARATOR = r"(?:\\;|\\,|\\quad|\\hspace\{[^{}]*\}|~|\s)*(?:---?|—|–|\$\\(?:cdot|bullet|diamond)\$|\$?\|\$?|\\textbar(?:\{\})?|\\textbullet(?:\{\})?)(?:\\;|\\,|\\quad|\\hspace\{[^{}]*\}|~|\s)*"


def drop_repeated_places(body: str) -> str:
    """{College, Pune}{Pune} prints the city twice: empty the second field."""
    return re.sub(r"(\{[^{}]*?,\s*([^{},]+(?:,[^{},]+)*)\})(\s*)\{\2(?:,[^{}]*)?\}", r"\1\3{}", body)


_YEAR = r"(?:(?:\d{1,2}/|[A-Z][a-z]{2,8}\.?\s+)?(?:19|20)\d\d)"
_RANGE = re.compile(rf"{_YEAR}\s*(?:--?-?|–|—|to)\s*(?:{_YEAR}|Present|Current|Now|Ongoing)", re.I)


def drop_invented_dates(body: str, resume_text: str) -> str:
    """Templates with a date slot tempt the model to fill it for undated projects.

    A range stays only when one line of the resume holds both of its ends.
    """
    def ends(text: str) -> set[str]:
        found = set(re.findall(r"(?:19|20)\d\d", text))
        return found | ({"now"} if re.search(r"present|current|now|ongoing|till date|to date", text, re.I) else set())

    dated = [ends(line) for line in (resume_text or "").splitlines()]
    return _RANGE.sub(lambda m: m.group(0) if any(ends(m.group(0)) <= line for line in dated) else "", body)


def tidy_layout(body: str) -> str:
    """Icons with nothing next to them, and rules drawn through the text above."""
    body = re.sub(r"(?:\\hfill\s*)?\\fa(?:Calendar|MapMarker)\*?(?:\\ |\{\}|~|[ \t])*(?=\\begin|\\par|\\\\|\n|$)", "", body)
    body = re.sub(r"\{(?:CGPA|GPA|Percentage)\s*:?\s*\}", "{}", body)
    # Large text keeps its own line height only if the paragraph ends inside the group.
    body = re.sub(r"(?m)^(\{\\fontsize\{.*)\}\\par[ \t]*$", r"\1\\par}", body)
    # A blank line between two columns puts one below the other.
    body = re.sub(r"\}\s*(\\hfill\s*\\vrule[^\n\\]*\\hfill)\s*(?=\\mainbody)", r"}\1", body)
    body = re.sub(r"\\textbf\{([^{}]*):\}(?=[ \t]*(?:\\\\|&\s*\\textbf))", r"\\textbf{\1}", body)
    # A line break with nothing before it, or right before a list, stops the compile.
    body = re.sub(r"(?m)^[ \t]*\\\\[ \t]*$\n?", "", body)
    body = re.sub(r"(?:\\hfill|\\\\)\s*(?=\\begin\{itemize\})", "\n", body)
    return re.sub(r"(?<!\\par)\s*\\hrule(?![a-zA-Z])(?!\s*(?:width|height))(?:\s*\\vspace\{[^{}]*\})?",
                  r"\\par\\vspace{3pt}\\hrule\\vspace{4pt}\n", body)


def drop_empty_links(body: str, resume_text: str) -> str:
    """Remove "LinkedIn" and similar header slots the candidate has no address for."""
    def cut(match: re.Match[str]) -> str:
        site = re.search(_PLACEHOLDER, match.group(0), re.I).group(0).lower()
        return match.group(0) if site in (resume_text or "").lower() else ""

    link = rf"(?:\\href\{{[^{{}}]*\}}\{{(?:\\\w+\{{)?{_PLACEHOLDER}\}}?\}}|\b{_PLACEHOLDER}\b)"
    first = re.search(r"\\section", body)
    end = first.start() if first else len(body)
    return re.sub(rf"{_SEPARATOR}{link}", cut, body[:end]) + body[end:]


def section_text(resume_text: str, key: str) -> str:
    lines = (resume_text or "").splitlines()
    return "\n".join("\n".join(lines[s:e]) for k, s, e in _sections(lines) if k == key)


def _final_text(item: Any) -> str:
    return re.sub(r"\s+", " ", (item.edited_text or item.suggestion or "")).strip()


NEW_PROJECT = "new_project"


def project_parts(text: str) -> tuple[str, list[str]]:
    """("Stock App | React, GraphQL", [its points]) of a project the resume does not have yet."""
    rows = [re.sub(r"\s+", " ", _strip_bullet(row.strip())[1]).strip() for row in (text or "").splitlines()]
    rows = [row for row in rows if row]
    return (rows[0].rstrip(" .:"), rows[1:]) if rows else ("", [])


def _insert_project(text: str, item: Any) -> Optional[str]:
    heading, points = project_parts(item.edited_text or item.suggestion or "")
    if not heading or not points:
        return None
    lines, block = text.splitlines(), [heading, *(f"\u2022 {point}" for point in points)]
    marks = _sections(lines)
    span = next(((s, e) for key, s, e in marks if key == "projects"), None)
    if span is None:  # a first project goes below the jobs
        after = [e for key, _, e in marks if key in ("experience", "skills", "summary")]
        if not after:
            return None
        at, block = max(after), ["PROJECTS", *block]
    else:
        at = span[1]
    while at > 0 and not lines[at - 1].strip():
        at -= 1
    return "\n".join(lines[:at] + block + lines[at:])


def _final_lines(item: Any) -> str:
    """The approved text; a rewrite may split one overloaded bullet into two lines."""
    parts = [re.sub(r"\s+", " ", _strip_bullet(part.strip())[1]).strip()
             for part in (item.edited_text or item.suggestion or "").splitlines()]
    return "\n• ".join(part for part in parts if part)


def summary_text(resume_text: str) -> Optional[str]:
    """The resume's whole summary or objective, as one line."""
    lines = (resume_text or "").splitlines()
    found = next(((s, e) for key, s, e in _sections(lines) if key == "summary"), None)
    return re.sub(r"\s+", " ", " ".join(lines[slice(*found)])).strip() or None if found else None


def _section_start(lines: list[str], start: int) -> int:
    """The heading line of a section whose content starts at ``start``."""
    return start - 1 if start > 0 and not _strip_bullet(lines[start - 1].strip())[0] and (
        _heading_key(lines[start - 1].strip(), None)[0] or _OTHER_HEADING.match(lines[start - 1].strip())) else start


LEAVE_OUT = "leave_out"  # category of a structure change that drops its target from this version
MOVE_LAST = "move_last"  # category of a structure change that puts its target at the end


_SECTION_NAMES = {"summary": "Summary", "skills": "Skills", "experience": "Experience", "projects": "Projects",
                  "education": "Education", "certifications": "Certifications", "publications": "Publications",
                  "awards": "Achievements"}


def place_of(line: str, resume_text: str) -> tuple[Optional[str], Optional[Entry]]:
    """(section name, job or project) a line of the resume stands in."""
    words = (line or "").split()
    if not words:
        return None, None
    match = re.search(r"\s+".join(re.escape(w) for w in words), resume_text or "", re.I)
    if not match:
        return None, None
    row = resume_text.count("\n", 0, match.start())
    entry = next((e for e in resume_entries(resume_text) if e.start <= row < e.end), None)
    key = next((k for k, s, e in reversed(_sections(resume_text.splitlines())) if s <= row < e), None)
    return _SECTION_NAMES.get(key, key.title() if key else None), entry


def is_fragment(part: str, resume_text: str) -> bool:
    """A few words out of the middle of a line: putting a whole sentence in their place garbles the line."""
    wanted = " ".join(part.split()).casefold()
    for line in (resume_text or "").splitlines():
        whole = " ".join(_strip_bullet(line.strip())[1].split())
        if wanted in whole.casefold():
            return len(wanted.split()) < 0.6 * len(whole.split())
    return False


def names_something(text: str) -> bool:
    """A figure or a name ("Instagram", "Streamlit"): the line says something a reader could look for."""
    return bool(re.search(r"\d", text) or re.search(r"(?<=[a-z,] )[A-Z]\w+", text))


def reorganise(text: str, item: Any) -> Optional[str]:
    """Apply a "structure" change that code understands, else None.

    With ``original`` that line is removed; with ``target`` that job or project
    moves to the top of its section, or to the end with category MOVE_LAST; for section "Projects" alone, the projects
    move above the experience.
    """
    if item.original:
        cut = _replace(text, item.original, "\0")
        if cut is None:
            return None
        return "\n".join(line for line in cut.split("\n") if _strip_bullet(line.replace("\0", "").strip())[1].strip(" •-*")
                         or "\0" not in line).replace("\0", "")
    lines = text.splitlines()
    if item.target:
        entries = resume_entries(text)
        entry = resolve_entry(item.target, entries)
        if entry is None:
            return None
        first = next(e for e in entries if e.section == entry.section)
        block = lines[entry.start:entry.end]
        if getattr(item, "category", None) == LEAVE_OUT:
            return "\n".join(lines[:entry.start] + lines[entry.end:])
        if getattr(item, "category", None) == MOVE_LAST:
            last = [e for e in entries if e.section == entry.section][-1]
            return "\n".join(lines[:entry.start] + lines[entry.end:last.end] + block + lines[last.end:])
        return "\n".join(lines[:first.start] + block + lines[first.start:entry.start] + lines[entry.end:])
    if section_key(item.section) == "projects":
        spans = {key: (_section_start(lines, s), e) for key, s, e in reversed(_sections(lines))}
        if "projects" not in spans or "experience" not in spans or spans["projects"] < spans["experience"]:
            return None
        (ps, pe), (es, _) = spans["projects"], spans["experience"]
        return "\n".join(lines[:es] + lines[ps:pe] + lines[es:ps] + lines[pe:])
    return None


def _replace(text: str, original: str, new: str) -> Optional[str]:
    """Replace ``original`` even where PDF extraction wrapped it over lines."""
    words = original.split()
    if not words:
        return None
    pattern = r"\s+".join(re.escape(w) for w in words)
    for flags in (0, re.IGNORECASE):
        match = re.search(pattern, text, flags)
        if match:
            return text[: match.start()] + new + text[match.end():]
    return None


_TOOL_ROW = re.compile(r"tool|infra|backend|devops|technolog|framework|librar|platform", re.I)


def skill_category(target: Optional[str], resume_text: str) -> Optional[str]:
    """The resume's own label for a skills category ("Backend" -> "Backend & Infra")."""
    lines = (resume_text or "").splitlines()
    span = next(((s, e) for key, s, e in _sections(lines) if key == "skills"), None)
    labels = [lines[i].partition(":")[0].strip() for i in range(*span) if ":" in lines[i]] if span else []
    wanted = _tokens(target)
    return (next((x for x in labels if wanted & _tokens(x)), None)
            or next((x for x in labels if _TOOL_ROW.search(x)), None))


def _add_skills(lines: list[str], span: tuple[int, int], target: Optional[str], text: str) -> bool:
    """Append skills to the matching category line. False when none matches."""
    label, _, rest = text.partition(":")
    if rest.strip():
        target, text = (target or label), rest
    rows = [i for i in range(*span) if ":" in lines[i]]
    filled = [i for i in range(*span) if lines[i].strip()]
    if not rows and filled:  # a plain list without categories
        have = {s.strip(" .•-").casefold() for i in filled for s in lines[i].split(",")}
        new = ", ".join(s.strip(" .") for s in text.split(",") if s.strip(" .") and s.strip(" .").casefold() not in have)
        if new and "," in lines[filled[-1]]:
            lines[filled[-1]] = lines[filled[-1]].rstrip(" ,.") + ", " + new
        elif new:
            lines.insert(filled[-1] + 1, f"• {new}")
        return True
    wanted = _tokens(target)
    match = next((i for i in rows if wanted & _tokens(lines[i].partition(":")[0])), None)
    if match is None:  # no such category: use the general tooling one
        match = next((i for i in rows if _TOOL_ROW.search(lines[i].partition(":")[0])), None)
    for i in [] if match is None else [match]:
        name, _, items = lines[i].partition(":")
        have = {s.strip().casefold() for s in items.split(",")}
        new = [s.strip(" .") for s in text.split(",") if s.strip(" .") and s.strip(" .").casefold() not in have]
        if new:
            lines[i] = lines[i].rstrip().rstrip(",") + ", " + ", ".join(new)
        return True
    return False


def apply_changes(resume_text: str, accepted: Iterable[Any]) -> tuple[str, list[Any]]:
    """Return the edited resume and the changes code could not place itself."""
    text = resume_text
    leftovers: list[Any] = []
    structure: list[Any] = []
    additions: list[Any] = []
    for item in accepted:
        new = _final_text(item)
        if not new:
            continue
        if item.type == "structure":
            structure.append(item)
        elif item.original:
            replaced = _replace(text, item.original, _final_lines(item))
            if replaced is None:
                leftovers.append(item)
            else:
                text = replaced
        else:
            additions.append(item)

    for item in additions:
        if getattr(item, "category", None) == NEW_PROJECT:
            grown = _insert_project(text, item)
            if grown is None:
                leftovers.append(item)
            else:
                text = grown
            continue
        new, lines = _final_text(item), text.splitlines()
        key = section_key(item.section)
        entry = resolve_entry(item.target, resume_entries(text))
        span = next(((s, e) for k, s, e in _sections(lines) if k == key), None)
        if entry and key != "skills":
            end = entry.end
            while end > entry.start + 1 and not lines[end - 1].strip():
                end -= 1
            lines.insert(end, f"• {new}")
        elif key == "summary" and span is None and _sections(lines):
            at = _section_start(lines, _sections(lines)[0][1])
            lines[at:at] = ["SUMMARY", new]
        elif key in ENTRY_SECTIONS or span is None:
            leftovers.append(item)
            continue
        elif key == "skills":
            if not _add_skills(lines, span, item.target, new):
                leftovers.append(item)
                continue
        else:
            end = span[1]
            while end > span[0] and not lines[end - 1].strip():
                end -= 1
            lines.insert(end, new if key == "summary" else f"• {new}")
        text = "\n".join(lines)
    for item in structure:
        changed = reorganise(text, item)
        if changed is None:
            leftovers.append(item)
        else:
            text = changed
    if text != resume_text:  # one bullet style, whatever the original mixed
        text = re.sub(r"(?m)^(\s*)[-*–]\s+(?=\S)", r"\1• ", text)
    return text, leftovers


_LINK_TEXT = re.compile(r"(?:https?://)?(?:www\.)?((?:linkedin|github|gitlab)\.com/[\w./-]+|[\w-]+(?:\.[\w-]+)*\.(?:in|com|dev|io|me|org|net)(?:/[\w./-]*)?)", re.I)


_MONTH_NAME = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?(?=\s*['’]?\d)|\b(?:present|current)\b", re.I)


def missing_content(latex: str, resume_text: str, *, limit: int = 12) -> list[str]:
    """Lines and contact links of the resume that the document left out.

    Templates describe the usual sections only, so a model drops the ones
    they do not mention (publications, for example) without saying so.
    """
    body = latex[latex.index("\\begin{document}"):] if "\\begin{document}" in latex else latex
    plain = [_tex_plain(line) for line in body.splitlines()]
    found = [{_stem(w) for w in _content_words(line)} for line in plain]
    everything = set().union(*found) if found else set()
    # One resume line ("Course A | Course B") may be set as several short lines.
    nearby = [set().union(*found[i:i + 10]) for i in range(len(found))]
    lines = (resume_text or "").splitlines()
    marks = _sections(lines)
    first = marks[0][1] if marks else 0

    missing = []
    raw = re.sub(r"\\([_&%#$])", r"\1", body).lower()
    for line in lines[:first]:
        for link in _LINK_TEXT.finditer(re.sub(r"\S+@\S+", " ", line)):
            if link.group(1).rstrip("/.").lower() not in raw:
                missing.append(f"contact link {link.group(1)}")
    for key, start, end in marks:
        for line in lines[start:end]:
            _, text = _strip_bullet(line.strip())
            # "Jan 2024" may be printed as "01/2024".
            words = {_stem(w) for w in _content_words(_MONTH_NAME.sub(" ", text))}
            if len(words) < 4:
                continue
            # Wrapped lines and split headings may be spread over the document.
            if max((_overlap(words, f) for f in found), default=0.0) < 0.5 and max(
                    (_overlap(words, f) for f in nearby), default=0.0) < 0.8 and (
                    _overlap(words, everything) < 0.8 or key not in ("summary", "skills")):
                missing.append(f"[{key}] {text[:200]}")
    return missing[:limit]


# A separator bar in running text; "$|$" and table column rules do not match.
_BARE_BAR = re.compile(r"(?<=[\s;])\|(?=[\s\\])")


def printable_bars(body: str) -> str:
    """The default LaTeX text font prints a bare "|" as a long dash."""
    return "\n".join(
        line if re.search(r"\\begin\{(?:tabular|array)", line) else _BARE_BAR.sub(r"\\textbar{}", line)
        for line in body.split("\n"))


def _overlap(needle: set[str], hay: set[str]) -> float:
    return len(needle & hay) / len(needle) if needle else 0.0


def placement_problems(latex: str, resume_text: str, accepted: Iterable[Any]) -> list[str]:
    """Approved additions that are missing from, or misplaced in, the document."""
    entries = resume_entries(resume_text)
    body = latex[latex.index("\\begin{document}"):] if "\\begin{document}" in latex else latex
    plain = [_tex_plain(line) for line in body.splitlines()]
    stems = [{_stem(w) for w in _content_words(line)} for line in plain]
    heads: dict[int, Entry] = {}
    for entry in entries:
        name = _tokens(entry.name)
        # The whole heading decides between "AI Engineer" under the name and the job of that title.
        whole = _tokens(entry.title) | name
        best = max(range(len(plain)), default=None,
                   key=lambda i: (_overlap(name, _tokens(plain[i])), _overlap(whole, _tokens(plain[i])), -len(_tokens(plain[i]))))
        if best is not None and _overlap(name, _tokens(plain[best])) >= 0.7:
            heads[best] = entry

    problems = []
    for item in accepted:
        if item.type != "addition" or section_key(item.section) == "skills":
            continue
        if getattr(item, "category", None) == NEW_PROJECT:  # its heading and points are lines of their own
            heading, points = project_parts(item.edited_text or item.suggestion or "")
            for part in (heading.partition("|")[0], *points):
                wanted = {_stem(w) for w in _content_words(part)}
                if wanted and max((_overlap(wanted, found) for found in stems), default=0) < 0.6:
                    problems.append(f'Approved point is missing: "{part.strip()[:160]}"')
            continue
        text = _final_text(item)
        wanted = {_stem(w) for w in _content_words(text)}
        entry = resolve_entry(item.target, entries)
        if len(wanted) < 3:
            continue
        at = max(range(len(stems)), default=None, key=lambda i: _overlap(wanted, stems[i]))
        if at is None or _overlap(wanted, stems[at]) < 0.6:
            where = f' under "{entry.name}"' if entry else ""
            problems.append(f'Approved point is missing{where}: "{text[:160]}"')
            continue
        if entry is None or entry not in heads.values():
            continue
        # The summary may state the same fact; one good match under the right heading is enough.
        close = [i for i in range(len(stems)) if _overlap(wanted, stems[i]) >= max(0.6, _overlap(wanted, stems[at]) - 0.15)]
        if not any(heads[max(above)] == entry for i in close if (above := [h for h in heads if h <= i])):
            problems.append(f'Approved point is in the wrong place, it belongs under "{entry.name}": "{text[:160]}"')
    return problems
