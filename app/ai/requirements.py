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
    # The dot of ".NET" stays: without it "nnU-Net" is a .NET project.
    words = [w for w in re.split(r"[\s/&-]+", term.strip(" ,;:()").rstrip(".")) if w]
    if not words:
        return None
    body = _SPACE.join(re.escape(w) for w in words)
    plural = r"(?:e?s)?" if words[-1][-1:].isalpha() else ""
    # "Go", "R" and "C" are words or letters of ordinary text unless the case fits.
    flags = 0 if len(term.strip()) <= 2 else re.I
    before = "" if words[0][0] == "." else r"(?<![\w+#.])"
    return re.compile(rf"{before}{body}{plural}(?![\w+#])", flags)


def mentions(term: str, text: str) -> bool:
    """``text`` names ``term``: word for word, by a known other name, or with its words close together."""
    term = (term or "").strip()
    pattern = _literal(term)
    if not pattern or not text:
        return False
    known = _alias_index().get(normalize_skill(term))
    if known in _CASE_SENSITIVE:
        return bool(_CASE_SENSITIVE[known].search(text)) or known in extract_skills(text, limit=400) or any(
            t in text.lower() for t in _IMPLIED.get(known.lower(), ()))
    if pattern.search(text):
        return True
    if term.startswith("."):
        return False
    low = text.lower()
    if any(t in low for t in _IMPLIED.get((known or term).lower(), ())) or known and known in extract_skills(text, limit=400):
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
            # "June - July 2025": the year belongs to both months.
            line = re.sub(r"\b([A-Z][a-z]{2,8})\.?(\s*[-\u2013\u2014]\s*)([A-Z][a-z]{2,8}\.?\s+(\d{4}))\b", r"\1 \4\2\3", line)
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
    text = re.sub(r"\s+", " ", str(value or "")).strip().rstrip(" .;,").lstrip(" ;,")
    # "Additional: SQL/NoSQL", "Backend: Java": the label of a list is not part of the name.
    return re.sub(r"^[A-Z][A-Za-z -]{2,24}:\s+(?=\S)", "", text)[:limit]


# Words of job posts that no resume line can show or disprove.
_SLOGAN = re.compile(
    r"without compromising|best practices|\bfoundation (?:in|of)\b|production[- ]ready|production[- ]grade|high[- ]quality|world[- ]class|"
    r"fast[- ]paced|team player|self[- ]?starter|passion|mindset|ownership|\bAI[- ]native\b|accelerat\w+ (?:delivery|development|innovation)|"
    r"practical knowledge|attention to detail|(?:communication|interpersonal|problem[- ]solving|analytical) skills?|"
    r"(?:front|back)[- ]?end (?:and|&) (?:front|back)[- ]?end|^collaborat\w+ with|cross[- ]functional|stakeholder|^(?:enterprise|business) (?:applications?|engineering|software|systems)$", re.I)


def _slogan(name: str, kind: str) -> bool:
    return kind != "tool" and bool(_SLOGAN.search(name)) and not extract_skills(name, limit=5)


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
        if line.strip() == _title(jd_text) or _YEARS.search(line) or re.search(r"\bor\b|\bsuch as\b|\be\.g|\s/\s", line):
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


def _shows(text: str, in_use: str) -> bool:
    """Every telling word of ``text`` stands in the jobs and projects."""
    words = _stems(text) - {"work", "product", "service", "servic", "skill", "project", "experience"}
    return bool(words) and words <= _stems(in_use)


_ALL_OF = re.compile(r"\s+(?:and|&)\s+|\s*,\s*", re.I)
_CHOICE = re.compile(r"\bor\b|\bsuch as\b|\blike\b|\be\.g|\s/\s|\w{4}/\w{4}", re.I)


def _own_terms(name: str, terms: list[str], jd_text: str) -> list[str]:
    """Without the tools the post asks for separately: Docker does not prove "AWS deployment"."""
    def separate(term: str) -> bool:
        if term == terms[0] or mentions(term, name) or not extract_skills(term, limit=3):
            return False
        line = next((x for x in jd_text.splitlines() if mentions(term, x)), "")
        return bool(line) and not _CHOICE.search(line)
    return [t for t in terms if not separate(t)]


# Names of a whole family: true for whoever shows one member of it.
_FAMILY = re.compile(r"^(?:sql|nosql|javascript|rest(?:ful)? apis?|ci/cd|(?:sql|nosql|vector|relational) (?:databases?|stores?)|cloud|rag(?: pipelines?)?)$", re.I)


def _job_word(name: str, terms: list[str], kind: str) -> str:
    """The job's word for something the resume shows under another name. Never another product: whoever used
    ChromaDB has shown "vector databases", not "Pinecone"."""
    for word in (terms[0], name):
        if len(word.split()) <= 4 and not re.search(r"\bor\b|\s/\s|\(", word) and (
                _FAMILY.match(word) or kind == "skill" and not _slogan(word, "skill") and not extract_skills(word, limit=2)):
            return word
    return ""


def _pairs(raw: Any) -> list[dict[str, Any]]:
    """"Docker and Kubernetes" is two requirements: having one of them is not having both."""
    out: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        name = _clean(item.get("requirement"), 80)
        parts = [p for p in _ALL_OF.split(name) if p]
        named = [extract_skills(p, limit=3) for p in parts]
        if len(parts) < 2 or not all(named) or item.get("kind") not in HARD_KINDS or re.search(r"\bor\b|/", name):
            out.append(item)
            continue
        for part, skills in zip(parts, named):
            terms = [t for t in item.get("terms") or [] if isinstance(t, str) and (mentions(part, t) or set(extract_skills(t, limit=3)) & set(skills))]
            out.append({**item, "requirement": part, "terms": [part, *terms], "gap": None, "closest": None})
    return out


_FULL_STACK = re.compile(r"\bfull[- ]?stack\b", re.I)
_FRONT = ("React", "Angular", "Vue.js", "Next.js", "Svelte", "JavaScript", "TypeScript")
_BACK = ("FastAPI", "Django", "Flask", "Node.js", "Express", "Spring Boot", ".NET", "Laravel", "Ruby on Rails", "Go")


_LLM_WORK = re.compile(r"^(?:LLMs?|large language models?|gen(?:erative )?AI)(?:[- ](?:based|powered))?\s+"
                       r"(?:(APIs?|API integrations?)|applications?|apps?|features?|systems?|solutions?|concepts?|technolog(?:y|ies))$", re.I)
# What a degree is in. It belongs to the education line, it is no skill to ask about.
_SUBJECT = re.compile(r"^(?:computer science|information technology|software engineering|engineering|mathematics|statistics)"
                      r"(?: degree| background| fundamentals)?$", re.I)
_LLM_MODEL = re.compile(r"\b(?:OpenAI|Anthropic|Claude(?! Code)|GPT-?\d|Gemini|Mistral|Llama)\b")
_LLM = re.compile(r"\bLLMs?\b|large language model", re.I)


def _llm_work(name: str, in_use: str) -> bool:
    """A product that runs on Claude or GPT is an LLM application and uses an LLM API, though no line says so."""
    asked = _LLM_WORK.match(name)
    return bool(asked and (_LLM_MODEL.search(in_use) or not asked.group(1) and _LLM.search(in_use)))


def borrowed(original: str, text: str, proof: str, items: Any) -> bool:
    """The new wording claims something this job asks for that this job or project never showed."""
    for r in items or []:
        if not isinstance(r, dict) or r.get("kind") not in HARD_KINDS or not isinstance(r.get("terms"), list):
            continue
        words = [str(r.get("name") or ""), *(str(t) for t in r["terms"])]
        new = [w for w in words if (pattern := _literal(w)) and pattern.search(text or "") and not pattern.search(original or "")]
        if new and not _any(words, proof) and not _llm_work(str(r.get("name") or ""), proof):
            return True
    return False


def _both_ends(in_use: str) -> bool:
    """One job or project names a front end and a back end: that is full-stack work, whatever it is called."""
    return any(_any(list(_FRONT), line) and _any(list(_BACK), line) for line in in_use.splitlines())


def reviewed(raw: Any, resume_text: str, jd_text: str) -> list[dict[str, Any]]:
    """The list of the requirements step. It read the whole post, so its merging is kept; its claims are still looked up."""
    in_use = _in_use(resume_text)
    out: list[dict[str, Any]] = []
    for item in _pairs(raw)[:30]:
        name = _clean(item.get("requirement"), 80)
        kind = item.get("kind") if item.get("kind") in KINDS else "skill"
        terms = list(dict.fromkeys(t for t in (_clean(t, 60) for t in (
            item.get("terms") if isinstance(item.get("terms"), list) else [])) if t))[:8] or [name]
        if kind in HARD_KINDS:
            terms = _own_terms(name, terms, jd_text)
            twin = _KIND_WORD.sub("", terms[0]).casefold()
            if any(r["kind"] in HARD_KINDS and _KIND_WORD.sub("", r["terms"][0]).casefold() == twin for r in out):
                continue
        asks = str(item.get("asks") or "").strip()
        if kind not in ("experience", "education") and _SUBJECT.match(name):
            continue
        if not name or _slogan(name, kind) or any(name.casefold() == r["name"].casefold() for r in out):
            continue
        if not (len(asks) > 2 and original_is_from_resume(asks, jd_text)) and not _any([name, *terms], jd_text):
            continue  # the job post never says it
        if kind in ("experience", "education") and any(r["kind"] == kind for r in out):
            continue
        claimed = item.get("status") if item.get("status") in CREDIT else "absent"
        closest, gap = _clean(item.get("closest"), 160), _clean(item.get("gap"), 300)
        if kind in ("experience", "education"):
            status, gap = _fact(kind, " ".join([name, asks]), terms, claimed, gap, resume_text)
        else:
            quote = str(item.get("evidence") or "").strip()
            status = _found(terms, resume_text, in_use)
            if kind != "tool" and claimed in ("shown", "partial") and len(quote) > 5 and original_is_from_resume(quote, resume_text):
                status = claimed if original_is_from_resume(quote, in_use) else max(status, "listed", key=CREDIT.__getitem__)
                if status == "listed" and closest and _shows(closest, in_use):
                    status = "partial"  # "only in the skills list", next to the project that shows it
            elif kind != "tool" and status == "shown" and claimed != "shown":
                status = "partial"  # one of its words is there, the work itself is not plain to see
            if status != "shown" and _FULL_STACK.search(name) and not extract_skills(name, limit=2) and _both_ends(in_use):
                status = "shown"
            if status != "shown" and (_llm_work(name, in_use) or name.lower() in _IMPLIED and mentions(name, in_use)):
                status = "shown"
        if closest and (kind in SOFT_KINDS or not _shows(closest, in_use)):
            closest = ""
        said = _literal(terms[0])
        out.append({"name": name, "terms": terms, "kind": kind, "must": item.get("must") is not False, "status": status,
                    "gap": gap if status in ("absent", "partial") else "",
                    "closest": closest if status in ("absent", "listed") and kind not in ("experience", "education") else "",
                    # The work is there; the job calls it something else.
                    "reword": bool(status == "shown" and kind in HARD_KINDS and said and not said.search(resume_text or "")
                                   and _job_word(name, terms, kind))})
    out = _either(out, jd_text)
    if len(out) >= MIN_REQUIREMENTS:
        out += [{**r, "closest": "", "reword": False} for r in _check(
            _skipped(out, jd_text), resume_text, jd_text, {r["name"].casefold() for r in out})]
    return out[:24]


def _either(rows: list[dict[str, Any]], jd_text: str) -> list[dict[str, Any]]:
    """"Java (Spring Boot) / .NET (C#)": two rows for one choice become one, met by either."""
    for line in jd_text.splitlines():
        sides = re.split(r"\s/\s", line)
        if len(sides) < 2:
            continue
        picked = [next((r for r in rows if r["kind"] in HARD_KINDS and _any([r["terms"][0]], side)), None) for side in sides]
        picked = [r for n, r in enumerate(picked) if r is not None and not any(r is p for p in picked[:n])]
        if len(picked) < 2:
            continue
        best = max(picked, key=lambda r: CREDIT[r["status"]])
        first = {**best, "name": " or ".join(r["name"] for r in picked)[:80], "must": any(r["must"] for r in picked),
                 "terms": list(dict.fromkeys(t for r in [best, *picked] for t in r["terms"]))[:10]}
        at = next(n for n, r in enumerate(rows) if r is picked[0])
        rows = [first if n == at else r for n, r in enumerate(rows) if n == at or not any(r is p for p in picked)]
    return rows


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
        if _slogan(name, kind) or kind == "experience" and any(r["kind"] == "experience" for r in out):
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
            total = f"about {have:g}" if have >= 1 else "under a year"
            return ("partial" if have >= need / 2 else "absent"), f"The job asks for {need:g}+ years and your dated jobs add up to {total}"
        if asked:
            return "absent", f"The job asks for {_years(asked.group(1)):g}+ years and your resume has no dated jobs to count"
    elif claimed == "absent" and _any(terms, resume_text):
        return "shown", ""
    return claimed, gap


def gaps(items: list[dict[str, Any]]) -> list[str]:
    """What to tell the candidate: must-haves first, absent before thin."""
    order = {"absent": 0, "partial": 1, "listed": 2}
    # Years and degrees last: no answer and no wording closes them.
    rows = sorted((r for r in items if r["status"] != "shown"), key=lambda r: (
        r["kind"] in ("experience", "education"), not r["must"], r["kind"] not in HARD_KINDS, order[r["status"]]))
    out = []
    for row in rows:
        name = row["name"][:1].upper() + row["name"][1:]
        if row["status"] == "listed":
            text = f"{name}: only named in your skills, summary or certificates. No job or project shows you using it"
        elif row["status"] == "partial":
            text = f"{name}: {row['gap']}" if row["gap"] else f"{name}: mentioned, but without any detail or result"
        elif row["kind"] in ("experience", "education") and row["gap"]:
            text = f"{name}: {row['gap']}"
        elif row.get("closest"):
            text = f"{name}: not in your resume. Closest: {row['closest']}"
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


def closable(gap: str) -> bool:
    """Not a matter of years or degrees, whatever the wording of the gap."""
    return not _NOT_ASKABLE.search(gap or "")


def in_resume(gap: str) -> bool:
    """The gap is about something the resume does touch on."""
    return "not in your resume" not in gap


def plain_question(gap: str) -> str:
    """A direct question for a gap the model asked nothing about."""
    name = gap_name(gap)
    if "only named in" in gap:
        return f"Your resume names {name}, but no job or project shows it. Where did you use it, and what for?"
    if "not in your resume" not in gap:
        return f"Your resume touches on {name}, but without detail. What exactly did you do, how often, and what came out of it?"
    return f"This job asks for {name}. Have you used or done this in any project or job, even one that is not on your resume? If yes, what did you do?"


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

    if len(soft) < 2:
        soft = []  # one duty says too little about a whole field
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
                     + (f", but in other words: say \"{word[:60]}\" in the line that shows it" if r.get("reword") and r.get("terms") and (
                         word := _job_word(str(r["name"]), [str(t) for t in r["terms"]], str(r["kind"]))) else "")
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


def skill_names(items: Any, skills_text: str, resume_text: str) -> list[str]:
    """What the jobs and projects show, this job asks for, and the Skills section does not name."""
    out = []
    for r in items or []:
        if not isinstance(r, dict) or r.get("kind") not in HARD_KINDS or r.get("status") not in ("shown", "partial") \
                or not isinstance(r.get("terms"), list) or not r["terms"]:
            continue
        terms = [str(t) for t in r["terms"]]
        written = [t for t in terms if (pattern := _literal(t)) and pattern.search(resume_text or "") and extract_skills(t, limit=2)]
        name = written[0] if r["kind"] == "tool" and written else _job_word(str(r.get("name") or ""), terms, r["kind"])
        if not name or len(name.split()) > 3 or _slogan(name, "skill"):
            continue
        if r["status"] == "partial" and not r.get("reword") and r["kind"] != "tool":
            continue
        if not ((pattern := _literal(name)) and pattern.search(skills_text or "")):
            out.append(name[:1].upper() + name[1:] if name.islower() else name)
    return list(dict.fromkeys(out))[:8]


def told_names(items: Any, stated: str, skills_text: str) -> list[str]:
    """Names the candidate's answers give for what the resume did not show ("Cursor" for "AI coding tools")."""
    out = []
    for r in items or []:
        if isinstance(r, dict) and r.get("kind") in HARD_KINDS and r.get("status") in ("absent", "listed") and isinstance(r.get("terms"), list):
            out += [t for t in (str(t) for t in r["terms"]) if len(t.split()) <= 3 and (pattern := _literal(t))
                    and pattern.search(stated or "") and not pattern.search(skills_text or "")][:2]
    return list(dict.fromkeys(out))[:8]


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
