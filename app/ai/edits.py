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


def is_already_first(change: str, entries: list[Entry]) -> bool:
    """A "move X to the top" change for an entry that already leads its section."""
    if not re.search(r"\b(?:first|top|lead(?:ing)?|start)\b", change or "", re.I):
        return False
    low = change.lower()
    lead = {e.section: e for e in reversed(entries)}
    found = [(low.find(re.split(r"\s[–—-]\s|\(", e.name)[0].strip().lower()), e) for e in entries]
    found = [(at, e) for at, e in found if at >= 0]
    return bool(found) and min(found, key=lambda f: f[0])[1] in lead.values()


def _final_text(item: Any) -> str:
    return re.sub(r"\s+", " ", (item.edited_text or item.suggestion or "")).strip()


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
    additions: list[Any] = []
    for item in accepted:
        new = _final_text(item)
        if not new:
            continue
        if item.type == "structure":
            leftovers.append(item)
        elif item.original:
            replaced = _replace(text, item.original, new)
            if replaced is None:
                leftovers.append(item)
            else:
                text = replaced
        else:
            additions.append(item)

    for item in additions:
        new, lines = _final_text(item), text.splitlines()
        key = section_key(item.section)
        entry = resolve_entry(item.target, resume_entries(text))
        span = next(((s, e) for k, s, e in _sections(lines) if k == key), None)
        if entry and key != "skills":
            end = entry.end
            while end > entry.start + 1 and not lines[end - 1].strip():
                end -= 1
            lines.insert(end, f"• {new}")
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
    return text, leftovers


_LINK_TEXT = re.compile(r"(?:https?://)?(?:www\.)?((?:linkedin|github|gitlab)\.com/[\w./-]+|[\w-]+(?:\.[\w-]+)*\.(?:in|com|dev|io|me|org|net)(?:/[\w./-]*)?)", re.I)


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
            words = {_stem(w) for w in _content_words(text)}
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
        best = max(range(len(plain)), default=None,
                   key=lambda i: (_overlap(name, _tokens(plain[i])), -len(_tokens(plain[i]))))
        if best is not None and _overlap(name, _tokens(plain[best])) >= 0.7:
            heads[best] = entry

    problems = []
    for item in accepted:
        if item.type != "addition" or section_key(item.section) == "skills":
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
        above = [i for i in heads if i <= at]
        if not above or heads[max(above)] != entry:
            problems.append(f'Approved point is in the wrong place, it belongs under "{entry.name}": "{text[:160]}"')
    return problems
