"""Facts of the resume that the typeset document lost, and putting them back.

The model that fills a template copies hundreds of lines and now and then
skips a small one: a grade, a figure, half a bullet. Comparing whole lines
misses that, so this looks at each figure and each name, and repairs the
document in code where the right place is certain.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from app.ai import edits
from app.ai.fact_check import _content_words, _numbers, _stem, _tex_plain
from app.services.resume_parser import _strip_bullet

# GSTR-1, FastAPI, BraTS, SQL. Ordinary capitalised words change too easily.
_NAME = re.compile(r"\b[A-Za-z]*[A-Z][A-Za-z]*[A-Z]\w*\b")
_ITEM = re.compile(r"^(\s*)(\\item\s+|\\resumeItem\{)(.*?)(\}?)\s*$")
_GRADE = re.compile(r"(?:\b(?:CGPA|GPA|Percentage|Grade|Score)\s*[:\-]?\s*)?\d+(?:\.\d+)?(?:\s*/\s*\d+|\s*%)?", re.I)
_YEAR = re.compile(r"(?:\b[A-Z][a-z]{2,8}\.? |\b\d{1,2}/)?\b(?:19|20)\d\d\b(?!.*\b(?:19|20)\d\d\b)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+\w")
_PHONE = re.compile(r"\+?\d[\d\s()-]{8,}\d")


@dataclass
class Line:
    section: str
    text: str
    bullet: bool
    lost: list[str] = field(default_factory=list)


def _lines(resume_text: str) -> list[Line]:
    """Every line under a heading, with bullets that wrapped joined again."""
    raw = (resume_text or "").splitlines()
    period = edits._bullets_end_with_period(raw)
    out: list[Line] = []
    for key, start, end in edits._sections(raw):
        open_bullet = False
        for text in (line.strip() for line in raw[start:end]):
            if not text:
                open_bullet = False
                continue
            bullet, plain = _strip_bullet(text)
            if not bullet and open_bullet and edits._is_wrapped(text, out[-1].text, period):
                out[-1].text += " " + text
                continue
            out.append(Line(key, plain.strip(), bool(bullet)))
            open_bullet = bool(bullet)
    return out


def _words(text: str) -> set[str]:
    return {_stem(w.rstrip(".")) for w in _content_words(text)}


def _split(latex: str) -> tuple[str, list[str]]:
    at = latex.find("\\begin{document}")
    return (latex[:at], latex[at:].split("\n")) if at >= 0 else ("", latex.split("\n"))


def _best(words: set[str], found: list[set[str]]) -> tuple[int, float]:
    if not found:
        return 0, 0.0
    scores = [edits._overlap(words, f) for f in found]
    at = max(range(len(found)), key=scores.__getitem__)
    return at, scores[at]


def _check(resume_text: str, body: list[str]) -> list[Line]:
    plain = [_tex_plain(line) for line in body]
    found = [_words(p) for p in plain]
    numbers = [_numbers(p) for p in plain]
    printed = Counter(n for line in numbers for n in line)
    names = {n.casefold() for p in plain for n in _NAME.findall(p)}
    text = " ".join(plain).casefold()
    lines = _lines(resume_text)
    wanted = Counter(n for line in lines for n in _numbers(line.text))
    everything = set().union(*found) if found else set()

    out = []
    for line in lines:
        words = _words(line.text)
        at, score = _best(words, found)
        near = set().union(*numbers[max(0, at - 1 if line.bullet else at - 5):at + (2 if line.bullet else 6)]) if numbers else set()
        line.lost = sorted(n for n in _numbers(line.text) if n not in near and printed[n] < wanted[n])
        line.lost += [n for n in dict.fromkeys(_NAME.findall(line.text)) if n.casefold() not in names and n.casefold() not in text]
        if line.bullet and words and not line.lost and (score < 0.5 if len(words) > 3 else words - everything):
            line.lost = [line.text]
        if line.lost:
            out.append(line)
    return out


def lost_facts(latex: str, resume_text: str, *, limit: int = 12) -> list[str]:
    """What a reader of the resume would no longer find in the document."""
    _, body = _split(latex)
    out = [f"[{line.section}] {', '.join(line.lost)[:120]} from: {line.text[:200]}" if line.lost != [line.text]
           else f"[{line.section}] {line.text[:200]}" for line in _check(resume_text, body)]
    raw = "\n".join(body)
    lines = (resume_text or "").splitlines()
    marks = edits._sections(lines)
    head = "\n".join(lines[:marks[0][1]] if marks else lines[:4])
    out += [f"contact detail {mail}" for mail in _EMAIL.findall(head)
            if mail.casefold() not in raw.replace("\\_", "_").casefold()]
    digits = re.sub(r"\D", "", raw)
    out += [f"contact detail {phone.strip()}" for phone in _PHONE.findall(head)
            if re.sub(r"\D", "", phone)[-10:] not in digits]
    return out[:limit]


def tex_escape(text: str) -> str:
    text = text.replace("\\", "/")
    text = re.sub(r"([&%$#_{}])", r"\\\1", text)
    return text.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}").replace("×", r"$\times$").replace("₹", "Rs. ")


def _grade(line: Line) -> Optional[str]:
    """The lost figure with its label ("CGPA 8.4", "86%"), when it is a grade."""
    figures = {n for n in line.lost if n[0].isdigit()}
    if line.section != "education" or len(figures) != 1:
        return None
    for match in _GRADE.finditer(line.text):
        if _numbers(match.group(0)) >= figures and re.search(r"[%/A-Za-z.]", match.group(0)):
            return match.group(0).strip()
    return None


def restore(latex: str, resume_text: str) -> str:
    """Put lost facts back where the place is certain; leave the rest alone."""
    head, body = _split(latex)
    everything = _lines(resume_text)
    for line in _check(resume_text, body):
        found = [_words(_tex_plain(row)) for row in body]
        at, score = _best(_words(line.text), found)
        if line.bullet:
            item = _ITEM.match(body[at])
            # Little is left of the bullet, but all of it comes from this one.
            stump = len(found[at]) >= 3 and edits._overlap(found[at], _words(line.text)) >= 0.8
            if item and (score >= 0.5 or stump):
                # Shortened too far: the approved wording goes back in.
                body[at] = f"{item[1]}{item[2]}{tex_escape(line.text)}{'}' if 'resumeItem' in item[2] else ''}"
                continue
            if score >= 0.5:
                continue
            n = next((i for i, other in enumerate(everything) if other.text == line.text and other.bullet), 0)
            above = everything[n - 1] if n else None
            if not above or not above.bullet or above.section != line.section:
                continue
            at, score = _best(_words(above.text), [f if _ITEM.match(row) else set() for f, row in zip(found, body)])
            item = _ITEM.match(body[at])
            if item and score >= 0.6:
                body.insert(at + 1, f"{item[1]}{item[2]}{tex_escape(line.text)}{'}' if 'resumeItem' in item[2] else ''}")
            continue
        grade = _grade(line)
        if not grade:
            continue
        # The school may be named on the line above or below the grade.
        n = next(i for i, other in enumerate(everything) if other.text == line.text)
        around = " ".join(o.text for o in everything[max(0, n - 1):n + 2] if o.section == "education")
        years = re.findall(r"\b(?:19|20)\d\d\b", line.text) or re.findall(r"\b(?:19|20)\d\d\b", around)
        if not years or score < 0.5:
            continue
        for i in sorted(range(max(0, at - 3), min(len(body), at + 5)), key=lambda i: (abs(i - at), -i)):
            date = _YEAR.search(body[i])
            if date and date.group(0).endswith(years[-1]):
                body[i] = body[i][:date.end()] + ", " + tex_escape(grade) + body[i][date.end():]
                break
    return head + "\n".join(body)
