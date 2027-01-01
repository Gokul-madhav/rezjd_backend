"""The job's requirements, checked one by one against the resume.

The analysis model lists what the job asks for and the words a resume would use
for it. Whether the resume really has it is decided here, by looking: a model
reading two documents at once reports gaps that are not there ("only 2 years"
for someone with six) and misses others. The same list is used for the gaps,
the scores before and after, and the suggestions, so they never disagree.

    shown    a job or project shows it in use
    partial  there, but thin: the model named what is missing
    listed   only named under Skills or in the summary
    absent   not in the resume
"""
from __future__ import annotations

import re
from datetime import date
from functools import lru_cache
from typing import Any, Optional

from app.ai import edits
from app.ai.fact_check import _IMPLIED, original_is_from_resume
from app.ai.style import _NUMBER_WORDS, _stems
from app.services.jobs.skills_vocab import _alias_index, _CASE_SENSITIVE, extract_skills, normalize_skill
from app.services.resume_parser import _find_dates

HARD_KINDS = ("tool", "skill")
SOFT_KINDS = ("duty", "knowledge", "soft")
KINDS = HARD_KINDS + SOFT_KINDS + ("experience", "education")
CREDIT = {"shown": 1.0, "partial": 0.6, "listed": 0.5, "absent": 0.0}
_ONLY_NAMED = ("skills", "summary", "certifications", "education", "languages")
# With fewer than this the list is too thin to score from.
MIN_REQUIREMENTS = 4

_SPACE = r"[\s/&-]+"
_YEARS = re.compile(
    r"\b(\d{1,2}|" + "|".join([*_NUMBER_WORDS, "one"]) + r")(?:\.\d)?\s*(?:\+|plus)?\s*(?:(?:-|–|to)\s*\d{1,2}\s*\+?\s*)?(?:years?|yrs?)\b", re.I)


@lru_cache(maxsize=4096)
def _literal(term: str) -> Optional[re.Pattern[str]]:
    words = [w for w in re.split(r"[\s/&-]+", term.strip(" .,;:()")) if w]
    if not words:
        return None
    body = _SPACE.join(re.escape(w) for w in words)
    plural = r"(?:e?s)?" if words[-1][-1:].isalpha() else ""
    # "Go", "R" and "C" are words or letters of ordinary text unless the case fits.
    flags = 0 if len(term.strip()) <= 2 else re.I
    return re.compile(rf"(?<![\w+#.]){body}{plural}(?![\w+#])", flags)


def mentions(term: str, text: str) -> bool:
    """``text`` names ``term``: word for word, by a known other name, or with its words close together."""
    term = (term or "").strip()
    pattern = _literal(term)
    if not pattern or not text:
        return False
    known = _alias_index().get(normalize_skill(term))
    if known in _CASE_SENSITIVE:
        return bool(_CASE_SENSITIVE[known].search(text)) or known in extract_skills(text, limit=400)
    if pattern.search(text):
        return True
    low = text.lower()
    if known and (known in extract_skills(text, limit=400) or any(t in low for t in _IMPLIED.get(known.lower(), ()))):
        return True
    # "vendor reconciliation" is there when a line says "reconciled 40 vendor accounts". Names of
    # products never match this way: "Meta Ads" next to "Google Analytics" is not "Google Ads".
    words = _stems(term)
    if len(words) < 2 or term != term.lower():
        return False
    for line in text.splitlines():
        # "reconciled" and "reconciliation" are the same work.
        found = [{w for w in words for s in _stems(part) if s == w or len(s) > 6 and len(w) > 6 and s[:7] == w[:7]}
                 for part in re.findall(r"[\w+#./]+", line)]
        if any(found[i] and set().union(*found[i:i + 7]) >= words for i in range(len(found))):
            return True
    return False


def _any(terms: list[str], text: str) -> bool:
    return any(mentions(term, text) for term in terms)


def _in_use(resume_text: str) -> str:
    """The resume without its summary, skills list, courses and certificates: what is left shows work."""
    lines = (resume_text or "").splitlines()
    marks = edits._sections(lines)
    if not any(key in edits.ENTRY_SECTIONS for key, _, _ in marks):
        return resume_text or ""
    return "\n".join("\n".join(lines[s:e]) for key, s, e in marks if key not in _ONLY_NAMED)


def _found(terms: list[str], resume_text: str, in_use: str) -> str:
    return "shown" if _any(terms, in_use) else "listed" if _any(terms, resume_text) else "absent"


def experience_years(resume_text: str, today: Optional[date] = None) -> Optional[float]:
    """Years covered by the dated jobs (overlaps counted once), or what the resume states if more."""
    today = today or date.today()
    lines = (resume_text or "").splitlines()
    months: set[int] = set()
    for key, start, end in edits._sections(lines):
        if key != "experience":
            continue
        for line in lines[start:end]:
            if re.match(r"\s*[•●▪◦*-]\s", line):
                continue
            first, last, current, found = _find_dates(line)
            if not found or not first or not (last or current):
                continue
            begin = int(first[:4]) * 12 + int(first[5:7]) - 1
            finish = today.year * 12 + today.month - 1 if current else int(last[:4]) * 12 + int(last[5:7]) - 1
            if 0 <= finish - begin < 720:
                # A year on its own ("2020 - 2022") ends when that year begins.
                months.update(range(begin, finish + (1 if re.search(r"[a-z]{3}|\d/\d", line, re.I) else 0)))
    stated = [_years(m.group(1)) for line in lines if re.search(r"experience", line, re.I) for m in _YEARS.finditer(line)]
    total = max([len(months) / 12, *stated], default=0.0)
    return round(total, 1) if total else None


def _years(word: str) -> float:
    return 1.0 if word.lower() == "one" else float(_NUMBER_WORDS.get(word.lower(), word))


def _clean(value: Any, limit: int) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip(" .;,")[:limit]


_LEAD_IN = re.compile(
    r"^(?:(?:strong|solid|good|hands-on|proven|basic|working|deep|prior)\s+)*"
    r"(?:(?:knowledge|experience|understanding|proficiency|expertise|familiarity|skills?)\s+(?:of|with|in)\s+)?", re.I)
_OPTIONAL = re.compile(r"\b(?:plus|preferred|advantage\w*|nice to have|bonus|desirable|good to have|optional)\b", re.I)


_LABEL = re.compile(r"^(?:about|what|who|why|how|your|our|the|key|job)?\s*[\w' /&-]{0,45}:?$", re.I)


def _title(jd_text: str) -> str:
    return next((line.strip() for line in (jd_text or "").splitlines() if line.strip()), "")


def job_lines(jd_text: str) -> list[str]:
    """The lines of a job post that can ask for something: no title, no headings. At most 40."""
    lines = [re.sub(r"^\s*[•●▪◦*-]\s*", "", line).strip() for line in (jd_text or "").splitlines()]
    if sum(1 for line in lines if line) < 5:  # pasted as one block
        lines = re.split(r"(?<=[.;])\s+", " ".join(lines))
    lines = [line for line in lines if line]
    kept = [line for n, line in enumerate(lines)
            if not (n == 0 and len(line.split()) < 10 or len(line.split()) < 5 and _LABEL.match(line) and (
                line.endswith(":") or re.search(r"\b(?:responsibilit|requirement|qualification|about|what|who|role|skills?$|overview|offer|benefit|nice to have|preferred)", line, re.I)))]
    return [line[:600] for line in (kept or lines)][:40]


def _needed(terms: list[str], jd_text: str) -> Optional[bool]:
    """False where the post calls it a plus, in that clause or in the heading above it."""
    found: Optional[bool] = None
    optional_list = False
    for line in (jd_text or "").splitlines():
        words = line.strip().split()
        if words and len(words) < 7 and not re.match(r"\s*[•●▪◦*-]", line) and not line.strip().endswith("."):
            optional_list = bool(_OPTIONAL.search(line))
        for clause in re.split(r"[;()]|(?<=[.])\s", line):
            if _any(terms, clause):
                if optional_list or _OPTIONAL.search(clause):
                    return False
                found = True
    return found


def _single(item: dict[str, Any]) -> list[dict[str, Any]]:
    """"Google Ads, Meta Ads and SEO" in one item is three requirements."""
    name = _clean(item.get("requirement") or item.get("name"), 200)
    terms = [_clean(t, 60) for t in (item.get("terms") if isinstance(item.get("terms"), list) else []) if _clean(t, 60)]
    item = {**item, "requirement": name, "terms": terms}
    if item.get("kind") == "experience" and not _YEARS.search(" ".join([name, *terms])):
        item["kind"] = "skill"  # "experience with Docker" is a skill, not a number of years
    if item.get("kind") not in (*HARD_KINDS, None):
        return [item]
    parts = []
    for part in re.split(r"\s*[,;]\s*(?:and\s+)?|\s+and\s+", name):
        own = [t for t in terms if (pattern := _literal(t)) and pattern.search(part)]
        if own:
            parts.append({**item, "requirement": _LEAD_IN.sub("", part) or part, "terms": own, "gap": None})
    return parts if len(parts) > 1 else [item]


def _skipped(rows: list[dict[str, Any]], jd_text: str) -> list[dict[str, Any]]:
    """Known skills the job names and the model's list left out."""
    have = {s for r in rows for s in extract_skills(" ; ".join([r["name"], *r["terms"]]), limit=400)}
    out = []
    for skill in extract_skills(jd_text, limit=60):
        if skill in have:
            continue
        line = next((x for x in re.split(r"[\n;]|(?<=[.])\s", jd_text) if mentions(skill, x)), "")
        if line.strip() == _title(jd_text) or _YEARS.search(line) or re.search(r"\bor\b|\bsuch as\b", line):
            continue  # a title, a field of work, or one of several accepted choices
        out.append({"requirement": skill, "terms": [skill], "kind": "tool"})
    return out


def check(raw: Any, resume_text: str, jd_text: str) -> list[dict[str, Any]]:
    """The model's list, with every status decided by what the resume says."""
    if isinstance(raw, dict):  # grouped by line of the job post
        raw = [item for group in raw.values() for item in (group if isinstance(group, list) else [group])]
    items = [one for item in (raw[:40] if isinstance(raw, list) else []) if isinstance(item, dict) for one in _single(item)]
    rows = _check(items, resume_text, jd_text, set())
    if len(rows) >= MIN_REQUIREMENTS:
        rows += _check(_skipped(rows, jd_text), resume_text, jd_text, {r["name"].casefold() for r in rows})
    return _joined(rows, jd_text)[:35]


_KIND_WORD = re.compile(r"\s+(?:manager|platform|tools?|software|skills?|databases?|books)$", re.I)


def _joined(rows: list[dict[str, Any]], jd_text: str) -> list[dict[str, Any]]:
    """Choices ("Mailchimp or HubSpot") and one tool under two names ("Meta Ads", "Meta Ads Manager") count once."""
    out: list[dict[str, Any]] = []
    for row in rows:
        twin = None
        for other in out if row["kind"] in HARD_KINDS else []:
            if other["kind"] not in HARD_KINDS:
                continue
            a, b = other["terms"][0], row["terms"][0]
            choice = re.search(rf"(?<!\w){re.escape(a)}(?:\s*,\s*[\w .+#-]{{2,30}}){{0,3}},?\s+or\s+{re.escape(b)}(?!\w)", jd_text, re.I)
            if choice or _KIND_WORD.sub("", a).casefold() == _KIND_WORD.sub("", b).casefold():
                twin = other
                if choice:
                    twin["name"] = f"{a} or {b}"
                break
        if twin is None:
            out.append(row)
            continue
        twin["terms"] = list(dict.fromkeys([*twin["terms"], *row["terms"]]))[:10]
        twin["must"] = twin["must"] or row["must"]
        if CREDIT[row["status"]] > CREDIT[twin["status"]]:
            twin.update(status=row["status"], gap=row["gap"])
    return out


def _check(items: list[dict[str, Any]], resume_text: str, jd_text: str, seen: set[str]) -> list[dict[str, Any]]:
    in_use, title = _in_use(resume_text), _title(jd_text)
    out: list[dict[str, Any]] = []
    for item in items:
        name = _LEAD_IN.sub("", _clean(item.get("requirement") or item.get("name"), 120))
        kind = item.get("kind") if item.get("kind") in KINDS else "skill"
        terms = [_clean(t, 60) for t in (item.get("terms") if isinstance(item.get("terms"), list) else []) if _clean(t, 60)]
        terms = list(dict.fromkeys(terms or [name]))[:7]
        if not name or name.casefold() in seen or (name.casefold() in title.casefold() and len(name) > 0.7 * len(title)):
            continue
        # A requirement the job post never states is the model's own idea.
        if kind not in ("experience", "education") and not _any([name, *terms], jd_text):
            continue
        # The same thing asked for twice ("AWS" as a duty and as a skill) counts once.
        if kind in HARD_KINDS and any(terms[0].casefold() == r["terms"][0].casefold() for r in out):
            continue
        seen.add(name.casefold())
        quote = str(item.get("evidence") or "").strip()
        quoted = len(quote) > 5 and original_is_from_resume(quote, resume_text)
        claimed = item.get("status") if item.get("status") in CREDIT else "absent"
        gap = _clean(item.get("gap"), 300)
        if kind in ("experience", "education"):
            status, gap = _fact(kind, name, terms, claimed, gap, resume_text)
        else:
            status = _found(terms, resume_text, in_use)
            if status == "absent" and quoted and claimed in ("shown", "partial") and kind not in HARD_KINDS:
                status = "partial" if claimed == "partial" else "shown"  # said in words we did not expect
            elif status in ("absent", "listed") and quoted and claimed in ("shown", "partial") and kind == "skill" \
                    and original_is_from_resume(quote, in_use):
                status = "partial"  # the work is there ("writing blog posts"), the job's word for it is not
            elif status == "shown" and claimed == "partial" and gap:
                status = "partial"
        out.append({"name": name, "terms": terms, "kind": kind,
                    "must": item.get("must") is not False if (needed := _needed(terms, jd_text)) is None else needed,
                    "status": status, "gap": gap if status in ("absent", "partial") else ""})
    return out


def _fact(kind: str, name: str, terms: list[str], claimed: str, gap: str, resume_text: str) -> tuple[str, str]:
    """Years and degrees: counted where they can be, never changed by wording."""
    if kind == "experience":
        asked = _YEARS.search(" ".join([name, *terms]))
        have = experience_years(resume_text)
        if asked and have:
            need = _years(asked.group(1))
            if have + 0.2 >= need:
                return "shown", ""
            return "partial", f"The job asks for {need:g}+ years and your dated jobs add up to about {have:g}"
    elif claimed == "absent" and _any(terms, resume_text):
        return "shown", ""
    return claimed, gap


def gaps(items: list[dict[str, Any]]) -> list[str]:
    """What to tell the candidate: must-haves first, absent before thin."""
    order = {"absent": 0, "partial": 1, "listed": 2}
    rows = sorted((r for r in items if r["status"] != "shown"), key=lambda r: (not r["must"], order[r["status"]]))
    out = []
    for row in rows:
        name = row["name"][:1].upper() + row["name"][1:]
        if row["status"] == "listed":
            text = f"{name}: only named in your skills or summary. No job or project shows you using it"
        elif row["status"] == "partial":
            text = f"{name}: {row['gap']}" if row["gap"] else f"{name}: mentioned, but without any detail or result"
        else:
            text = f"{name}: not in your resume"
            # The model's own words only when they add something, such as the closest thing that is there.
            if row["kind"] != "tool" and re.search(r"\b(?:but|closest|only|instead|although|resume (?:shows|has|says))\b", row["gap"], re.I):
                text += f". {row['gap'][:1].upper()}{row['gap'][1:]}"
        out.append(f"{text}{'' if row['must'] else ' (nice to have)'}."[:500])
    return out


def gap_name(gap: str) -> str:
    """"Kubernetes" from "Kubernetes: not in your resume (nice to have)."; empty for a gap worded otherwise."""
    name, colon, _ = (gap or "").partition(": ")
    return name.strip() if colon and len(name.split()) <= 12 else ""


_NOT_ASKABLE = re.compile(r"\byears?\b|\bdegree\b|\bbachelor|\bmaster'?s\b|\bno specific gaps\b", re.I)


def askable(gap: str) -> bool:
    """An answer can close this gap. Years and degrees are what they are."""
    return bool(gap_name(gap)) and not _NOT_ASKABLE.search(gap)


def plain_question(gap: str) -> str:
    """A direct question for a gap the model asked nothing about."""
    name = gap_name(gap)
    if "only named in" in gap:
        return f"Your resume names {name}, but no job or project shows it. Where did you use it, and what for?"
    return f"This job asks for \u201c{name}\u201d. Have you done this in a job, a project or a course? If yes, where, and what did you do?"


def usable(items: Any) -> bool:
    return isinstance(items, list) and sum(
        1 for r in items if isinstance(r, dict) and r.get("kind") in HARD_KINDS + SOFT_KINDS
        and isinstance(r.get("terms"), list) and r.get("status") in CREDIT) >= MIN_REQUIREMENTS


def after_edits(items: list[dict[str, Any]], before: str, after: str) -> list[dict[str, Any]]:
    """The same requirements against the edited resume. Nothing gets worse; only what the text shows gets better."""
    in_use = _in_use(after)
    old = {re.sub(r"\W+", " ", line).strip().casefold() for line in (before or "").splitlines()}
    new_lines = "\n".join(line for line in in_use.splitlines() if re.sub(r"\W+", " ", line).strip().casefold() not in old)
    out = []
    for row in items:
        if not isinstance(row, dict) or row.get("status") not in CREDIT or not isinstance(row.get("terms"), list):
            continue
        status = row["status"]
        if row.get("kind") in HARD_KINDS + SOFT_KINDS:
            terms = [str(t) for t in row["terms"]]
            now = _found(terms, after, in_use)
            if status == "partial":
                now = "shown" if _any(terms, new_lines) else status  # a line about it gained something
            status = max(status, now, key=CREDIT.__getitem__)
        out.append({**row, "status": status})
    return out


def _share(items: list[dict[str, Any]], value: Any) -> Optional[float]:
    total = sum(1.0 if r.get("must") else 0.5 for r in items)
    return sum((1.0 if r.get("must") else 0.5) * value(r) for r in items) / total if total else None


def measure(items: list[dict[str, Any]], resume_text: str) -> dict[str, float]:
    """Shares between 0 and 1 for the parts of the rubric that depend on the requirements."""
    hard = [r for r in items if r["kind"] in HARD_KINDS]
    soft = [r for r in items if r["kind"] in SOFT_KINDS]

    def worded(row: dict[str, Any]) -> float:
        # Software looks for the job's own words; another name for the same thing is worth less.
        pattern = _literal(row["terms"][0])
        if pattern and pattern.search(resume_text or ""):
            return 1.0
        return 0.7 if _any(row["terms"], resume_text) else 0.5 if CREDIT[row["status"]] else 0.0

    shares = {"keywords": _share(hard + soft, worded),
              "hard_skills": _share(hard, lambda r: CREDIT[r["status"]]),
              "domain": _share(soft, lambda r: CREDIT[r["status"]])}
    return {key: value for key, value in shares.items() if value is not None}


def block(items: Any) -> str:
    """The list as the writing prompts see it."""
    says = {"shown": "shown in the resume", "listed": "only listed, no bullet shows it in use",
            "partial": "in the resume, but thin", "absent": "NOT in the resume"}
    rows = [r for r in items or [] if isinstance(r, dict) and r.get("status") in says and r.get("name")
            and r.get("kind") in HARD_KINDS + SOFT_KINDS]
    return "\n".join(f"- {'must' if r.get('must') else 'nice to have'}: {str(r['name'])[:120]} - {says[r['status']]}"
                     for r in rows[:30])


def same_thing(text: str, items: Any) -> str:
    """Other names of whatever ``text`` already names ("RAG" -> "retrieval augmented generation")."""
    return " ".join(str(t) for r in items or [] if isinstance(r, dict) and isinstance(r.get("terms"), list)
                    and r.get("kind") in HARD_KINDS and _any([str(t) for t in r["terms"]], text) for t in [r.get("name", ""), *r["terms"]])


def proven_names(items: Any) -> str:
    """Names of skills and duties the resume shows in other words ("LLM applications" for a chatbot)."""
    return "\n".join(str(r["name"]) for r in items or [] if isinstance(r, dict) and r.get("status") in ("shown", "partial")
                     and r.get("kind") in ("skill", "duty") and r.get("name") and " or " not in str(r["name"]))


def proven_tools(items: Any, source_text: str, written: str) -> list[str]:
    """Tools the job names that the material proves and the resume does not name in the job's words."""
    return [str(r["terms"][0]) for r in items or [] if isinstance(r, dict) and r.get("kind") == "tool"
            and isinstance(r.get("terms"), list) and r["terms"] and len(str(r["terms"][0]).split()) <= 3
            and _any([str(r["terms"][0])], source_text)
            and not ((pattern := _literal(str(r["terms"][0]))) and pattern.search(written))]


def asked_for(text: str, items: Any) -> bool:
    """``text`` is a sign of something this job asks for."""
    return any(_any([str(t) for t in r["terms"]], text) for r in items or []
               if isinstance(r, dict) and isinstance(r.get("terms"), list) and r.get("kind") in HARD_KINDS + SOFT_KINDS)


def unproven(items: Any, source_text: str) -> list[dict[str, Any]]:
    """Requirements that neither the resume nor the answers back up."""
    return [r for r in items or [] if isinstance(r, dict) and r.get("kind") in HARD_KINDS + SOFT_KINDS
            and isinstance(r.get("terms"), list) and r.get("status") == "absent"
            and not _any([str(t) for t in r["terms"]], source_text)]


def claimed_without_proof(text: str, rows: list[dict[str, Any]]) -> list[str]:
    """Names of unproven requirements that ``text`` claims anyway, in the job's own words."""
    return [r["name"] for r in rows
            if (pattern := _literal(str(r["terms"][0]))) and pattern.search(text or "")]
