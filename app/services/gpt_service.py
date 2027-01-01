"""Resume AI tasks.

Every function here is a thin, typed wrapper around one workflow in
``app.ai.workflows``. Prompts and model choices are resolved at run time by
``app.ai.engine`` (admin-controlled via Prompt Studio); nothing in this module
embeds a prompt or names a model. Anything code can compute exactly - input
plausibility, keyword coverage, section completeness, score aggregation,
fact checks - is done in Python instead of by a model.
"""
from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
import uuid
from typing import Iterable, Any, List, Optional

from fastapi import HTTPException
from openai import OpenAI

from app.ai import (
    ai_check, deterministic, edits, fact_check, facts as resume_facts, judge, requirements as job_requirements,
    style as wording,
)
from app.ai.engine import AIContext, AITaskError, get_settings, run_task, strip_fences
from app.config import OPENAI_API_KEY, OPENAI_MAX_RETRIES, OPENAI_TIMEOUT_SECONDS
from app.models import (
    AnalyzeResponse,
    QAPair,
    QuestionDetail,
    QuestionsResponse,
    RoastFinding,
    RoastResponse,
    Suggestion,
    SuggestionsResponse,
    SuggestionValidation,
)
from app.services.latex_compiler import ONE_PAGE_MARK
from app.services.templates import get_template

logger = logging.getLogger(__name__)

client = None


def _get_client():
    """Lazily build the OpenAI client.

    Created on first use so the API can boot (and serve non-AI endpoints such
    as LaTeX -> PDF compilation) without an ``OPENAI_API_KEY``. Per-task
    timeouts and retry counts are applied by the engine via ``with_options``.
    """
    global client
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=503, detail="AI features are temporarily unavailable.")
    if client is None:
        client = OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=float(OPENAI_TIMEOUT_SECONDS),
            max_retries=OPENAI_MAX_RETRIES,
        )
    return client


# ---------------------------------------------------------------------------
# 1. Input validation + analysis
# ---------------------------------------------------------------------------
def precheck_inputs(resume_text: str, jd_text: str) -> str:
    """Free, deterministic input check. Raises 422 for unusable inputs.

    Returns ``"ok"`` when both documents are clearly what they claim to be,
    or ``"unsure"`` when the model classifier should have a look. Routers call
    this before reserving a credit so obviously bad input is never charged.
    """
    verdict, reasons = deterministic.document_plausibility(resume_text, jd_text)
    if verdict == "reject":
        raise HTTPException(status_code=422, detail=" | ".join(reasons))
    return verdict


def _validate_resume_and_jd(resume_text: str, jd_text: str, ctx: Optional[AIContext]) -> None:
    """Model classifier, used only when the deterministic check is unsure."""
    try:
        result = run_task(
            "document_validation",
            {"resume_excerpt": resume_text, "jd_excerpt": jd_text},
            ctx=ctx,
        ).data or {}
    except AITaskError:
        # A classifier failure must not block the user; analysis proceeds.
        return

    errors = []
    if not result.get("is_resume") or _as_int(result.get("resume_confidence"), 100) < 40:
        errors.append(
            "The uploaded resume does not appear to be a valid resume/CV. "
            f"Reason: {result.get('resume_reason', 'Unknown')}. Please upload a proper resume document."
        )
    if not result.get("is_jd") or _as_int(result.get("jd_confidence"), 100) < 40:
        errors.append(
            "The job description provided does not appear to be a valid job posting. "
            f"Reason: {result.get('jd_reason', 'Unknown')}. Please paste a real job description."
        )
    if errors:
        raise HTTPException(status_code=422, detail=" | ".join(errors))


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


_SCORE_GUIDANCE_OPTIMISED = (
    "CONTEXT: this resume was already tailored by RezJd. If it is well structured and closely "
    "matches the job, the judgement items should score in their upper range. Do not discount "
    "artificially, and still list any remaining gaps."
)
_SCORE_GUIDANCE_DEFAULT = (
    "CONTEXT: score strictly, exactly as an enterprise ATS and a sceptical recruiter would. "
    "Most untailored resumes land in the lower half of each range. Award the top of a range "
    "only on strong, explicit evidence - never as encouragement."
)


def _list_requirements(resume_text: str, job_lines: list[str], jd_text: str, ctx: Optional[AIContext]) -> list[dict[str, Any]]:
    """What the job really asks for. Empty when the step is not available: the analysis has its own, rougher list."""
    try:
        data = run_task("job_requirements", {
            "resume_text": resume_text, "job_lines": "\n".join(f"- {line}" for line in job_lines)}, ctx=ctx).data
        return job_requirements.reviewed(data.get("requirements"), resume_text, jd_text)
    except Exception:
        logger.warning("Requirements step failed; using the analysis's own list", exc_info=True)
        return []


def analyze_resume_jd(
    resume_text: str,
    jd_text: str,
    is_rezjd_generated: bool = False,
    ctx: Optional[AIContext] = None,
) -> AnalyzeResponse:
    if precheck_inputs(resume_text, jd_text) == "unsure":
        _validate_resume_and_jd(resume_text, jd_text, ctx)

    facts = deterministic.resume_facts(resume_text)
    coverage = deterministic.keyword_coverage(resume_text, jd_text)
    job_lines = job_requirements.job_lines(jd_text)
    pool = ThreadPoolExecutor(max_workers=1)  # both read the same two documents, so neither waits for the other
    listing = pool.submit(_list_requirements, resume_text, job_lines, jd_text, ctx)
    pool.shutdown(wait=False)
    data = run_task(
        "resume_analysis",
        {
            "resume_text": resume_text,
            "job_description": jd_text,
            "deterministic_findings": deterministic.findings_block(facts, coverage),
            "score_guidance": _SCORE_GUIDANCE_OPTIMISED if is_rezjd_generated else _SCORE_GUIDANCE_DEFAULT,
        },
        ctx=ctx,
    ).data

    # The model names the requirements; code looks each one up in the resume.
    required = listing.result()
    if not job_requirements.usable(required):
        required = job_requirements.check(data.get("requirements"), resume_text, jd_text)
    checked = job_requirements.usable(required)
    breakdown = deterministic.aggregate_scores(
        data.get("ats"), data.get("match"), facts, coverage, required if checked else None, resume_text)
    if checked:
        gaps = job_requirements.gaps(required)[:20]
        named = [r for r in required if r["kind"] in job_requirements.HARD_KINDS + job_requirements.SOFT_KINDS]
        matched = [r["name"] for r in named if r["status"] != "absent"]
        missing = [r["name"] for r in named if r["status"] == "absent"]
        coverage = {**coverage, "matched": matched, "missing": missing, "coverage": round(len(matched) / len(named), 3)}
    else:  # the requirements step was not available, or its list is too thin to rely on
        gaps = [str(g).strip()[:500] for g in data.get("gaps") or [] if str(g).strip()][:20]
        gaps = deterministic.drop_false_gaps(gaps, resume_text)
    if not gaps:
        gaps = ["No specific gaps were identified against this job description."]
    issues = deterministic.formatting_issues(facts)
    for issue in data.get("formatting_issues") or []:
        text = str(issue).strip()[:300]
        if text and text not in issues:
            issues.append(text)

    return AnalyzeResponse(
        ats_score=breakdown["ats_score"],
        match_score=breakdown["match_score"],
        gaps=gaps,
        resume_summary=str(data.get("resume_summary") or "")[:8000],
        jd_summary=str(data.get("jd_summary") or "")[:8000],
        breakdown={k: breakdown[k] for k in ("ats", "match", "ats_max", "match_max", "measured", "requirements")
                   if k in breakdown},
        matched_skills=coverage["matched"][:80],
        missing_skills=coverage["missing"][:80],
        keyword_coverage=coverage["coverage"],
        sections_present=facts["sections_present"],
        sections_missing=facts["sections_missing"],
        formatting_issues=issues[:30],
        stats={
            "word_count": facts["word_count"],
            "bullet_count": facts["bullet_count"],
            "statement_count": facts["statement_count"],
            "quantified_count": facts["quantified_count"],
            "contact": facts["contact"],
        },
    )


# ---------------------------------------------------------------------------
# 2. Gap-filling questions
# ---------------------------------------------------------------------------
# Questions about unclear work, after the gaps. They help, but nobody has to answer them to go on.
MAX_CLARITY_QUESTIONS = 5


def generate_questions(
    gaps: List[str], resume_text: str, jd_text: str, ctx: Optional[AIContext] = None
) -> QuestionsResponse:
    max_questions = _as_int(get_settings().get("generation", {}).get("max_questions"), 15)
    max_questions = max(3, min(15, max_questions))
    data = run_task(
        "question_generation",
        {
            "gaps": "\n".join(f"[{i + 1}] {g}" for i, g in enumerate(gaps)),
            "resume_text": resume_text,
            "job_description": jd_text,
            "unclear_lines": "\n".join(f"- {line}" for line, _ in edits.lines_to_fix(resume_text)[:8]) or "None found.",
            "max_questions": max_questions,
        },
        ctx=ctx,
    ).data

    entries = edits.resume_entries(resume_text)
    details: list[QuestionDetail] = []
    weak: list[QuestionDetail] = []
    order: dict[int, list[int]] = {}  # question -> numbers of the gaps it is about
    for item in data.get("questions") or []:
        if isinstance(item, dict):
            text = str(item.get("question") or "").strip()
            why = str(item.get("why") or "").strip()
            optional = bool(item.get("optional", False))
            about = str(item.get("about") or "")
            closes = [n for n in (_as_int(i, 0) for i in item.get("gap_indices") or [] if not isinstance(i, (list, dict)))
                      if 1 <= n <= len(gaps) and job_requirements.closable(gaps[n - 1])] if isinstance(item.get("gap_indices"), list) else []
        else:
            text, why, optional, about, closes = str(item).strip(), "", False, "", []
        if text and not closes and isinstance(item, dict) and isinstance(item.get("gap_indices"), list) and any(
                1 <= _as_int(n, 0) <= len(gaps) for n in item["gap_indices"] if not isinstance(n, (list, dict))):
            continue  # only about years or a degree
        if text:
            text = wording.plain_question(text)
            if closes and not any(job_requirements.in_resume(gaps[n - 1]) for n in closes) and edits.entry_named_in(text, entries) \
                    and not re.search(r"\b(?:any|other|else)\b", text, re.I):
                text = job_requirements.plain_question(gaps[closes[0] - 1])  # asked about one project only
            if len(closes) == 1 and not job_requirements.in_resume(gaps[closes[0] - 1]) and (
                    name := job_requirements.gap_name(gaps[closes[0] - 1])) and not (
                    wording._stems(name) & wording._stems(text) or job_requirements.mentions(name, text)):
                text = job_requirements.plain_question(gaps[closes[0] - 1])  # labelled Kubernetes, asks about AWS
            entry = edits.resolve_entry(about, entries) or edits.entry_named_in(text, entries)
            if re.search(r"\banywhere\b", text, re.I):
                entry = None  # the answer may belong to any project, so it must not be tied to one
            # "Have you used GraphQL in any project?" and the same about CI/CD are two questions.
            if any(wording.same_question(text, d.question) and (not closes or not order[id(d)] or set(closes) & set(order[id(d)]))
                   for d in details + weak):
                continue
            detail = QuestionDetail(question=text[:1000], why=why[:600], optional=optional,
                                    about=entry.title if entry else None,
                                    gap=" and ".join(filter(None, (job_requirements.gap_name(gaps[n - 1]) for n in closes[:2])))[:300] or None)
            if not closes and entry and any(map(job_requirements.askable, gaps)):
                detail.optional = True
            if closes:
                detail.optional = all("(nice to have)" in gaps[n - 1] for n in closes) if job_requirements.gap_name(
                    gaps[closes[0] - 1]) else optional
            if closes and all(any(n in order[id(d)] for d in details) for n in closes):
                continue  # one question for each gap is enough
            if not closes and any(map(job_requirements.askable, gaps)) and sum(1 for d in details if not order[id(d)]) >= MAX_CLARITY_QUESTIONS:
                continue
            if closes and not any(job_requirements.in_resume(gaps[n - 1]) for n in closes):
                detail.about = None  # it may have been anywhere, also in work the resume leaves out
            order[id(detail)] = closes
            # A figure the resume does not have would put words in the candidate's mouth.
            invented = fact_check._numbers(text) - fact_check._numbers(resume_text + " " + " ".join(gaps))
            (weak if invented or wording.weak_question(text) else details).append(detail)
    # A weak question is only better than having almost none.
    details = details + weak[:max(0, 3 - len(details))]
    # Every gap an answer can close gets its question, in the order of the gaps.
    covered = {n for d in details for n in order.get(id(d), [])}
    for n, gap in enumerate(gaps, 1):
        if n not in covered and job_requirements.askable(gap):
            extra = QuestionDetail(question=job_requirements.plain_question(gap), why="This job asks for it, and your resume does not show it.",
                                   optional="(nice to have)" in gap, gap=job_requirements.gap_name(gap))
            order[id(extra)] = [n]
            details.append(extra)
    details.sort(key=lambda d: min(order.get(id(d)) or [len(gaps) + 1]))
    details = details[:max_questions]
    if not details:
        raise AITaskError("Question generation returned no questions.", "invalid_output")
    return QuestionsResponse(questions=[d.question for d in details], details=details, places=[e.title for e in entries][:60])


# ---------------------------------------------------------------------------
# 3. Suggestions (rewrites + grounded additions + structure)
# ---------------------------------------------------------------------------
_VALID_TYPES = {"rewrite", "addition", "structure"}
_VALID_IMPACT = {"high", "medium", "low"}
_IMPACT_ORDER = {"high": 0, "medium": 1, "low": 2}


def _detected_issues_block(facts: dict[str, Any], resume_text: str = "") -> str:
    lines = [f"{fault}: {text}" for text, fault in edits.lines_to_fix(resume_text)[:16]]
    if edits.only_internships(resume_text):
        lines.append("Experience holds only internships: consider Projects above Experience (step 5).")
    for weak in facts["weak_openers"][:8]:
        lines.append(f'Weak opener "{weak["opener"]}": {weak["text"]}')
    for text in facts["long_paragraphs"][:3]:
        lines.append(f"Long paragraph (over 45 words): {text}")
    for text in facts["repeated_statements"][:4]:
        lines.append(f"Repeated statement: {text}")
    tense = facts["tense"]
    if min(tense["past"], tense["present"]) >= 3:
        lines.append("Bullets mix past and present tense.")
    return "\n".join(lines) or "None detected."


_LAST = re.compile(r"^\s*last\W*$|\blast under \w+\.$", re.I)
_LEAVE_OUT = re.compile(r"^\s*leave out\W*$|^Leave .* out of this version\.$", re.I)
_MARKER = re.compile(r"(?m)^\s*[•●▪◦*–-]\s+")


def _structure_item(section, target, original, text, resume_text, entries):
    """(section, target, original, text) for a reorganisation, or None when there is nothing to do.

    The wording is written here so it always says exactly what code will do.
    """
    if original:
        if edits._replace(resume_text, original, "") is None:
            return None
        return section, None, original, f'Remove this line: "{original}"'
    entry = edits.resolve_entry(target, entries)
    if entry:
        if not _LAST.search(text) and not _LEAVE_OUT.search(text) and next(e for e in entries if e.section == entry.section) == entry:
            return None  # already first
        name = "Projects" if entry.section == "projects" else "Experience"
        if _LEAVE_OUT.search(text):
            if name != "Projects" or sum(e.section == "projects" for e in entries) < 3:
                return None
            return name, entry.title, None, f'Leave "{entry.name}" out of this version.'
        if _LAST.search(text):
            if name != "Projects" or [e for e in entries if e.section == entry.section][-1] == entry:
                return None
            return name, entry.title, None, f'List "{entry.name}" last under {name}.'
        return name, entry.title, None, f'List "{entry.name}" first under {name}.'
    if edits.section_key(section) == "projects":
        probe = Suggestion(id="x", section="Projects", type="structure", suggestion="x")
        if edits.reorganise(resume_text, probe) is None:
            return None
        return "Projects", None, None, "Put Projects above Experience."
    return None


def _one_point_each(raw_items: list[Any]) -> list[Any]:
    """An addition of two lines is two bullets, each accepted on its own."""
    out: list[Any] = []
    for item in raw_items:
        if isinstance(item, dict) and item.get("category") == edits.NEW_PROJECT:
            out.append(item)
            continue
        lines = [x.strip() for x in str(item.get("suggestion") or "").splitlines() if x.strip()] \
            if isinstance(item, dict) else []
        single = (len(lines) < 2 or item.get("type") != "addition" or item.get("original")
                  or edits.section_key(str(item.get("section") or "")) in ("summary", "skills"))
        out += [item] if single else [{**item, "suggestion": line} for line in lines]
    return out


def build_suggestions(
    raw_items: list[Any], *, resume_text: str, source_text: str, limit: int,
    jd_text: str = "", answers: str = "", requirements: Iterable[dict[str, Any]] = (),
    placed: Iterable[tuple[str, str]] = (),
) -> list[Suggestion]:
    """Turn raw model items into validated suggestions (drops unusable ones)."""
    entries = edits.resume_entries(resume_text)
    requirements = list(requirements or [])
    unproven = job_requirements.unproven(requirements, source_text)
    told = answers or (source_text[len(resume_text):] if source_text.startswith(resume_text) else source_text)
    weak_texts = [w["text"].casefold() for w in deterministic.resume_facts(resume_text)["weak_openers"]]
    summary = edits.summary_text(resume_text)
    has_summary_item = False
    skills_text = edits.section_text(resume_text, "skills")
    bullets = [wording._stems(line) for line in resume_text.splitlines()]
    out: list[Suggestion] = []
    seen: set[str] = set()
    said: list[set[str]] = []
    changed: list[str] = []
    for item in _one_point_each(raw_items):
        if not isinstance(item, dict):
            continue
        text = _MARKER.sub("", str(item.get("suggestion") or "")).strip()
        original = item.get("original")
        original = _MARKER.sub("", str(original)).strip() if isinstance(original, str) and original.strip() else None
        kind = item.get("type") if item.get("type") in _VALID_TYPES else ("rewrite" if original else "addition")
        if kind == "rewrite" and not original:
            kind = "addition"
        section = str(item.get("section") or "Experience").strip()[:100] or "Experience"
        target = str(item.get("target") or "").strip()[:300] or None
        if kind != "structure" and edits.section_key(section) == "summary":
            # A new summary replaces the old one instead of being added below it.
            if has_summary_item:
                continue
            has_summary_item, original = True, summary
            kind = "rewrite" if summary else "addition"
        if kind == "structure":
            described = _structure_item(section, target, original, text, resume_text, entries)
            if described is None:
                continue
            section, target, original, text = described
        if kind == "addition" and original:
            # New facts merged into an existing bullet replace that bullet.
            kind = "rewrite" if fact_check.original_is_from_resume(original, resume_text) else kind
            original = original if kind == "rewrite" else None
        if item.get("category") == edits.NEW_PROJECT:
            project = _new_project(item, text, entries, told, source_text, unproven) if kind == "addition" else None
            if project and not any(s.category == edits.NEW_PROJECT and wording._stems(s.suggestion.splitlines()[0]) ==
                                   wording._stems(project.suggestion.splitlines()[0]) for s in out):
                out.append(project)
            continue
        place, place_entry = edits.place_of(original, resume_text) if original else (None, None)
        if place and not (kind != "structure" and edits.section_key(section) == "summary"):
            section = place  # where the line really stands, whatever the model called it
        if kind == "rewrite" and place == "Skills":
            # Rewriting the list could drop skills unnoticed; only what is new is offered.
            label, colon, rest = text.partition(":")
            kind, original, target, text = "addition", None, label if colon else target, rest if colon else text
        elif kind == "rewrite" and place in ("Education", "Certifications"):
            continue
        elif original and place_entry and _is_heading(original, place_entry, resume_text):
            continue  # a job or project keeps its name and its tools; what an answer adds goes into a line of its own
        elif kind == "rewrite" and place_entry and wording._stems(original) - wording._GENERIC \
                and not wording._stems(original) & wording._stems(text):
            # Another fact in its place would take the line out without saying so.
            kind, original, target = "addition", None, place_entry.title
        if kind == "structure" and original and (
                place in ("Summary", "Education", "Certifications", "Skills")
                or summary and re.sub(r"\s+", " ", original).endswith(summary) or job_requirements.asked_for(original, requirements)):
            continue
        if original and place_entry and edits.is_fragment(original, resume_text):
            continue
        if kind == "structure" and original and place_entry and edits.names_something(original):
            continue  # it may be thin, but it names real work; a rewrite can help, a cut cannot
        if kind == "structure" and original and place_entry:
            block = resume_text.splitlines()[place_entry.start + 1:place_entry.end]
            gone = sum(1 for s in out if s.type == "structure" and s.original and s.target == place_entry.title)
            if sum(1 for line in block if edits._strip_bullet(line.strip())[0]) - gone <= 1:
                continue  # a job or project needs something under its heading
        # One line of the resume gets one change; a second could not be applied.
        plain = re.sub(r"\W+", " ", original or "").casefold().strip()
        if plain and any(plain in other or other in plain for other in changed):
            continue
        # A "rewrite" must rewrite something that is really in the resume.
        if kind == "rewrite" and edits._replace(resume_text, original, "") is None:
            continue
        if kind != "structure":
            text = wording.polish(text, source_text)
            if wording.is_not_resume_text(text):
                continue
        is_summary = kind != "structure" and edits.section_key(section) == "summary"
        if is_summary:
            text = re.sub(r"^([\w /&-]{3,40}), (?=[a-z]+ing\b)", r"\1 ", text)
            figures = fact_check._numbers(original or "")
            if re.match(r"(?:[A-Z][a-z]+ed|Built|Wrote|Ran|Made|Led)\b", text) or \
                    len(figures) >= 3 and len(figures & fact_check._numbers(text)) < min(3, len(figures) / 2):
                has_summary_item = False
                continue  # it must say who this is, and keep the results the candidate already states
            text = _own_title(wording.drop_borrowed_field(text, source_text, jd_text), source_text, jd_text, entries)
        if kind != "structure" and not is_summary and len(PAST.findall(resume_text)) >= 2:
            text = wording.past_tense(text)
        if kind == "rewrite" and not is_summary:
            low = original.casefold()
            weak = any(w[:80] in low or low in w for w in weak_texts)
            known = " ".join([told, place_entry.title if place_entry else "", job_requirements.same_thing(original, requirements)])
            text = _without_padding(original, text, known)
            if text is None:
                continue
            if re.match(r"(?:Made|Built|Created|Wrote|Developed|Designed)\b", original) and \
                    re.sub(r"\W+", " ", original).casefold().split()[1:] == re.sub(r"\W+", " ", text).casefold().split()[1:]:
                continue  # "Made a demo" -> "Built a demo"
            if wording.rewrite_problem(original, text, jd_text=jd_text, answers=answers, weak_opener=weak):
                continue
            if place_entry and job_requirements.borrowed(original, text, "\n".join(
                    resume_text.splitlines()[place_entry.start:place_entry.end] + _told_about(place_entry, list(placed) or [("", told)], entries)), requirements):
                continue  # true of another project, not of this one
            parts = [p for p in text.splitlines() if p.strip()]
            before, after = wording._stems(original), wording._stems(text)
            fresh = after - before - wording._GENERIC
            if len(parts) == 1 and not weak and len(fresh) <= 1 and not fresh & (wording._stems(jd_text) | wording._stems(answers)) \
                    and len(after) >= 0.75 * len(before) and (not wording.MOULD.search(original) or sum(
                        1 for s in out if s.type == "rewrite" and s.original and wording.MOULD.search(s.original)) >= 2):
                continue  # the same words in another order: one more decision, and nothing gained
            if len(parts) > 1 and (len(text.split()) < 16 or min(len(p.split()) for p in parts) < 5):
                continue  # one short line cut in two says no more than before
        if kind == "addition" and wording.is_skill_list(text):
            section = "Skills"
        if kind == "addition" and edits.section_key(section) == "skills":
            target = edits.skill_category(target, resume_text)
            text = ", ".join(s.strip(" .") for s in text.split(",")
                             if s.strip(" .") and s.strip(" .").casefold() not in _NOT_A_SKILL and wording.is_backed(s, resume_text + "\n" + told) and not re.search(rf"(?<![\w]){re.escape(s.strip(' .'))}(?![\w])", skills_text, re.I))
            if not text:
                continue
        if kind != "structure" and not is_summary and edits.section_key(section) != "skills" \
                and wording.is_padding(text, source_text):
            continue
        unplaced = False
        if kind == "addition" and edits.section_key(section) != "skills":
            # The heading decides the section, so a project's bullet can never
            # be filed under Experience.
            entry = edits.resolve_entry(target, entries)
            target = entry.title if entry else None
            if entry:
                section = "Projects" if entry.section == "projects" else "Experience"
            if entry and len((wording._stems(text) - wording._GENERIC) & wording._stems(told)) < 2 \
                    and not fact_check._numbers(text) & fact_check._numbers(told):
                continue  # nobody said this work was done in this job
            if any(len(wording._stems(text) & line) >= 0.75 * max(1, len(wording._stems(text))) for line in bullets):
                continue  # the resume already says this
            unplaced = entry is None and bool(entries) and edits.section_key(section) in edits.ENTRY_SECTIONS
        needs_info = item.get("needs_info")
        needs_info = str(needs_info).strip()[:1000] if isinstance(needs_info, str) and needs_info.strip() else None
        verdict = fact_check.check_suggestion(
            suggestion_type="addition" if is_summary else kind, original=original, suggested=text,
            source_text=source_text, needs_info=needs_info,
        )
        if kind == "rewrite" and not is_summary and verdict["status"] == "needs_confirmation" and not needs_info and "\n" not in text:
            # "... for production systems": without the claim at the end the line may simply be right.
            shorter = _TAIL.sub("", text.rstrip(" .")) + "."
            if shorter.rstrip(".") != text.rstrip(" .") and not wording.rewrite_problem(
                    original, shorter, jd_text=jd_text, answers=answers, weak_opener=weak):
                again = fact_check.check_suggestion(suggestion_type=kind, original=original, suggested=shorter, source_text=source_text)
                if again["status"] == "verified":
                    text, verdict = shorter, again
        if is_summary and verdict["status"] != "verified":
            # One job term nobody proved ("D2C") must not cost the whole summary.
            trimmed = text
            for term in fact_check.unproven_terms(jd_text, source_text):
                trimmed = re.sub(rf"\b{re.escape(term)}\s+(?=\w)", "", trimmed)
            broken = re.search(r"\b(?:and|or|with|in|of|for)\s+(?:and|or|with|in|of|for)\b|,\s*(?:and\s*)?[,.]|\b(?:and|or|with)\s*[,.]", trimmed)
            if trimmed != text and not broken:
                again = fact_check.check_suggestion(suggestion_type="addition", original=original, suggested=trimmed,
                                                    source_text=source_text, needs_info=needs_info)
                if again["status"] == "verified":
                    text, verdict = trimmed, again
        if is_summary and verdict["status"] != "rejected":
            text, verdict = _without_borrowed(text, verdict, source_text, jd_text)
        if verdict["status"] == "rejected":
            continue
        claimed = [] if kind == "structure" else [
            name for name in job_requirements.claimed_without_proof(text, unproven)
            if name.casefold() not in (original or "").casefold()]
        if claimed:
            verdict["status"] = "needs_confirmation"
            verdict["flags"].append({"code": "job_term_unproven", "values": claimed[:5]})
            verdict["messages"].append(fact_check._FLAG_MESSAGES["job_term_unproven"])
        if unplaced:
            verdict["status"] = "needs_confirmation"
            verdict["flags"].append({"code": "placement_unclear", "values": []})
            verdict["messages"].append(fact_check._FLAG_MESSAGES["placement_unclear"])
        leaves_out = kind == "structure" and (
            bool(original) and edits.section_key(section) == "publications"
            or bool(target) and bool(_LEAVE_OUT.search(text)))
        if leaves_out:  # never part of "accept all": the user decides
            verdict = {"status": "needs_confirmation", "flags": [{"code": "leaves_out_entry", "values": []}],
                       "messages": [fact_check._FLAG_MESSAGES["leaves_out_entry"]]}
        elif kind == "structure" and original:
            verdict = _removal_verdict()
        key = text.casefold()
        words = wording._stems(text)
        if key in seen or (kind == "addition" and len(words) >= 5 and any(
                len(words & other) >= 0.7 * len(words) for other in said)):
            continue
        if kind != "structure" and not is_summary:
            said.append(words)
        seen.add(key)
        if plain and not is_summary:
            changed.append(plain)
        keywords = [str(k).strip()[:60] for k in item.get("jd_keywords") or [] if str(k).strip()][:12]
        evidence = item.get("evidence")
        out.append(Suggestion(
            id=str(uuid.uuid4()),
            section=section,
            # For a changed or removed line: the job or project it stands in, so the page can group by it.
            target=(place_entry.title if place_entry else None) if original else target,
            original=original[:8000] if original else None,
            suggestion=text[:8000],
            reason=str(item.get("reason") or "").strip()[:2000],
            impact=item.get("impact") if item.get("impact") in _VALID_IMPACT else "medium",
            type=kind,
            category=edits.LEAVE_OUT if leaves_out else edits.MOVE_LAST
            if kind == "structure" and target and _LAST.search(text)
            else str(item.get("category") or "").strip()[:60] or None,
            style=str(item.get("style") or "").strip()[:40] or None,
            jd_keywords=keywords,
            evidence=str(evidence).strip()[:2000] if isinstance(evidence, str) and evidence.strip() else None,
            needs_info=needs_info,
            validation=SuggestionValidation(**verdict),
            status="needs_clarification" if needs_info else "pending",
        ))
    out = _one_skills_change(_one_line_per_fact(out, resume_text))
    # What the candidate told us comes first, then by impact.
    out.sort(key=lambda s: (s.type == "structure", s.type != "addition", _IMPACT_ORDER[s.impact]))
    return out[:limit]


_NOT_A_SKILL = {"compliance", "testing", "security", "documentation", "development", "collaboration", "deployment", "ai concepts", "teamwork"}
PAST = re.compile(r"(?m)^\s*[•●▪◦*–-]\s+(?:[A-Z][a-z]+ed|Built|Wrote|Ran|Made|Led|Cut|Set)\b")
_TAIL = re.compile(r",?\s+(?:by\s+|while\s+)?[a-z]+ing\b[^,;]*$|,?\s+(?:with|for|to)\s+[^,;]*$")


def _told_about(entry: Any, placed: list[tuple[str, str]], entries: list[Any]) -> list[str]:
    """The answers, without those the candidate gave about another job or project."""
    kept = []
    for question, answer in placed:
        where = re.match(r"\[([^\]]+)\]", question)
        if where and where.group(1) == "New project":
            continue
        named = edits.resolve_entry(where.group(1), entries) if where else None
        named = named or edits.entry_named_in(answer, entries) or edits.entry_named_in(question, entries)
        if named is None or named.start == entry.start:
            kept.append(answer)
    return kept


def _is_heading(original: str, entry: Any, resume_text: str) -> bool:
    first = resume_text.splitlines()[entry.start]
    squash = lambda value: re.sub(r"\W+", " ", value or "").casefold().strip()  # noqa: E731
    return bool(squash(original)) and squash(original) in squash(first) or squash(first) in squash(original)


def _new_project(item: dict[str, Any], text: str, entries: list[Any], told: str, source_text: str,
                 unproven: list[dict[str, Any]]) -> Optional[Suggestion]:
    """A project the candidate described in an answer and the resume does not have. Everything in it comes from there."""
    heading, points = edits.project_parts(text)
    name, _, tools = (part.strip() for part in heading.partition("|"))
    named = wording._stems(name)
    if not points or not named or edits.resolve_entry(name, entries):
        return None
    tools = ", ".join(t.strip(" .") for t in tools.split(",") if t.strip(" .") and wording.is_backed(t, told))
    known = told + "\n" + name
    kept, flags, messages = [], [], []
    for point in points[:3]:
        point = wording.past_tense(wording.polish(point, source_text))
        verdict = fact_check.check_suggestion(suggestion_type="addition", original=None, suggested=point, source_text=known)
        # Another project's facts do not belong here, so only the answers count as proof.
        if verdict["status"] == "rejected" or len((wording._stems(point) - wording._GENERIC) & wording._stems(told)) < 2:
            continue
        claimed = job_requirements.claimed_without_proof(point, unproven)
        if claimed:
            verdict["flags"].append({"code": "job_term_unproven", "values": claimed[:5]})
            verdict["messages"].append(fact_check._FLAG_MESSAGES["job_term_unproven"])
        kept.append(point)
        flags += [f for f in verdict["flags"] if f not in flags]
        messages += [m for m in verdict["messages"] if m not in messages]
    if not kept:
        return None
    needs_info = None if len(named & wording._stems(told)) >= len(named) / 2 else "What is this project called?"
    return Suggestion(
        id=str(uuid.uuid4()), section="Projects", type="addition", category=edits.NEW_PROJECT, target=None,
        suggestion="\n".join([f"{name} | {tools}" if tools else name, *kept])[:8000],
        reason=str(item.get("reason") or "You described this project in your answers, and it shows something this job asks for.").strip()[:2000],
        impact="high", jd_keywords=[str(k).strip()[:60] for k in item.get("jd_keywords") or [] if str(k).strip()][:12],
        evidence=str(item.get("evidence") or "").strip()[:2000] or None, needs_info=needs_info,
        validation=SuggestionValidation(status="needs_confirmation" if flags or needs_info else "verified", flags=flags, messages=messages),
        status="needs_clarification" if needs_info else "pending",
    )


def _without_padding(original: str, text: str, known: str) -> Optional[str]:
    """The rewrite without detail nobody gave for this line, or None when it has nothing else to offer.

    "Helped during audit" -> "Helped during audit by preparing supporting documents" sounds likely and is a guess.
    """
    allowed = wording._stems(original) | wording._stems(known) | wording._GENERIC

    def guessed(candidate: str) -> int:
        # The first word of a line is its verb; choosing a better one is the point of a rewrite.
        return len(set().union(*(wording._stems(" ".join(line.split()[1:])) for line in candidate.splitlines()), set()) - allowed)

    if guessed(text) < 2:
        return text
    shorter = _TAIL.sub("", text.rstrip(" .")) + "."
    return shorter if "\n" not in text and len(shorter.split()) >= 4 and guessed(shorter) < 2 else None


def _without_borrowed(text: str, verdict: dict[str, Any], source_text: str, jd_text: str) -> tuple[str, dict[str, Any]]:
    """A summary without the sentences that only repeat the job post; flagged when too little would be left."""
    if not wording.borrowed_phrases(text, source_text, jd_text):
        return text, verdict
    for phrase in wording.borrowed_phrases(text, source_text, jd_text):  # "... and content for a consumer brand."
        text = re.sub(rf"\s+(?:for|in|at|with|on|across)\s+(?:an?\s+|the\s+)?{re.escape(phrase)}s?(?=[,.]|\s+with\b)", "", text, flags=re.I)
    if not wording.borrowed_phrases(text, source_text, jd_text):
        return text, verdict
    sentences = re.split(r"(?<=[.])\s+(?=[A-Z])", text)
    kept = " ".join(s for s in sentences if not wording.borrowed_phrases(s, source_text, jd_text))
    if len(kept.split()) >= 25:
        again = fact_check.check_suggestion(suggestion_type="addition", original=None, suggested=kept, source_text=source_text)
        if again["status"] == "verified":
            return kept, again
    return text, {
        "status": "needs_confirmation",
        "flags": verdict["flags"] + [{"code": "borrowed_phrase", "values": wording.borrowed_phrases(text, source_text, jd_text)[:4]}],
        "messages": verdict["messages"] + [fact_check._FLAG_MESSAGES["borrowed_phrase"]]}


def _removal_verdict() -> dict[str, Any]:
    """A removal is always the candidate's own decision, never part of "accept all"."""
    return {"status": "needs_confirmation", "flags": [{"code": "removes_line", "values": []}],
            "messages": [fact_check._FLAG_MESSAGES["removes_line"]]}


def _own_title(summary: str, source_text: str, jd_text: str, entries: list[Any]) -> str:
    """The summary calls the candidate by the title they held, not by the title of the job post."""
    first = next((line.strip() for line in jd_text.splitlines() if line.strip()), "")
    wanted = re.split(r"\s+[-–—|(@]|,|:", first)[0].strip()
    jobs = [e for e in entries if e.section == "experience"]
    if not jobs:
        return summary
    def borrowed(match: re.Match[str]) -> str:
        field = match.group(2).strip()
        own = field.casefold() in source_text.casefold() or not wording._stems(field) <= wording._stems(jd_text)
        return match.group(0) if own else match.group(1)

    # "Software engineer for machine learning platforms": the employer's field, not the candidate's.
    summary = re.sub(r"^((?:[\w/&-]+ ){1,4}?[\w/&-]+) (?:for|in|across) ((?:[\w&/-]+ ?){1,5}?)(?=\s+(?:with|who)\b|\s+\w+ing\b|[,.])",
                     borrowed, summary, count=1)
    held = re.split(r"\s+[-–—|(@]|,|\|", jobs[0].name)[0].strip()
    if not 0 < len(held.split()) < 6 or not 1 < len(wanted.split()) < 6 or wanted.casefold() in source_text.casefold():
        return summary
    return re.sub(rf"^{re.escape(wanted)}\b", held, summary, count=1, flags=re.I)


def _one_line_per_fact(items: list[Suggestion], resume_text: str) -> list[Suggestion]:
    """"Filed GST returns every month" next to "Filed GSTR-1 and GSTR-3B every month, no late fee": the fuller
    line takes the place of the thin one."""
    def same(a: str, b: str) -> bool:
        first, second = wording._stems(a), wording._stems(b)
        if min(len(first), len(second)) < 4:
            return False
        # "GSTR-1", "300-question", "64%": two lines that share these are about the same thing.
        figures = [set(re.findall(r"[\w.-]*\d[\w%-]*", value)) for value in (a, b)]
        return len(first & second) >= (0.5 if len(figures[0] & figures[1]) >= 2 else 0.7) * min(len(first), len(second))

    changed = [s for s in items if s.type == "rewrite" and s.target]
    out = [s for s in items if s.type != "addition" or not any(
        other.target == s.target and same(other.suggestion, s.suggestion) for other in changed)]
    points = [s for s in out if s.type == "addition" and s.target]
    twice = [b for n, b in enumerate(points) if any(a.target == b.target and same(a.suggestion, b.suggestion) for a in points[:n])]
    out = [s for s in out if not any(s is b for b in twice)]
    # "GST filing." left standing next to "Filed GSTR-1 and GSTR-3B every month": the new line replaces it.
    touched = {re.sub(r"\W+", " ", s.original).casefold().strip() for s in items if s.original}
    for text, fault in edits.lines_to_fix(resume_text):
        said = wording._stems(text) - wording._GENERIC
        if len(text.split()) > 3 or len(said) < 2 or re.sub(r"\W+", " ", text).casefold().strip() in touched:
            continue
        _, entry = edits.place_of(text, resume_text)
        fuller = next((s for s in out if s.type == "addition" and entry and s.target == entry.title and all(
            any(a[:3] == b[:3] for a in wording._stems(s.suggestion)) for b in said)), None)
        if fuller is not None:
            out[next(n for n, s in enumerate(out) if s is fuller)] = fuller.model_copy(update={"type": "rewrite", "original": text})
    for thin in [s for s in items if s.type == "rewrite" and s.target and len(s.suggestion.split()) <= 7
                 and not re.search(r"\d", s.suggestion)]:
        said = wording._stems(thin.suggestion) - wording._GENERIC
        fuller = next((s for s in out if s.type == "addition" and s.target == thin.target and said
                       and len(said & wording._stems(s.suggestion)) >= 0.5 * len(said)), None)
        if fuller is not None and wording.loses_facts(thin.original or "", fuller.suggestion) is False:
            out[out.index(thin)] = fuller.model_copy(update={"type": "rewrite", "original": thin.original})
            out = [s for s in out if s is not fuller]
    return out


def _one_skills_change(items: list[Suggestion]) -> list[Suggestion]:
    """All new skills of a category are one decision."""
    out: list[Suggestion] = []
    for item in items:
        first = next((s for s in out if s.type == "addition" and item.type == "addition" and s.target == item.target
                      and edits.section_key(s.section) == edits.section_key(item.section) == "skills"), None)
        if first is None:
            out.append(item)
            continue
        have = {s.strip().casefold() for s in first.suggestion.split(",")}
        new = [s.strip() for s in item.suggestion.split(",") if s.strip() and s.strip().casefold() not in have]
        flags = first.validation.flags + [f for f in item.validation.flags if f not in first.validation.flags]
        first.suggestion = ", ".join([first.suggestion, *new])
        first.jd_keywords = list(dict.fromkeys([*first.jd_keywords, *item.jd_keywords]))[:12]
        if flags:
            first.validation = SuggestionValidation(
                status="needs_confirmation", flags=flags,
                messages=list(dict.fromkeys([*first.validation.messages, *item.validation.messages])))
    return out


def _unused_answers(answered: List[QAPair], suggestions: List[Suggestion]) -> List[QAPair]:
    """Answers that state a fact no bullet picked up; standing in the summary alone is not enough."""
    used = [wording._stems(s.suggestion) for s in suggestions
            if s.type != "structure" and edits.section_key(s.section) != "summary"]
    unused = []
    for qa in answered:
        facts = wording._stems(wording.stated_facts(qa.answer))
        figures = wording._all_numbers(wording.stated_facts(qa.answer))
        told = set().union(*(wording._all_numbers(s.suggestion) for s in suggestions
                             if s.type != "structure" and edits.section_key(s.section) != "summary"), set())
        if len(figures - told) >= 2:
            unused.append(qa)
        elif len(facts) >= 4 and not any(len(facts & text) >= min(4, len(facts) * 0.4) for text in used):
            unused.append(qa)
    return unused


def _unfixed_lines(resume_text: str, suggestions: List[Suggestion]) -> list[tuple[str, str]]:
    """Weak bullets that no rewrite or removal touches."""
    squash = lambda value: re.sub(r"\W+", " ", value or "").casefold().strip()  # noqa: E731
    touched = [squash(s.original) for s in suggestions if s.original]
    return [(text, fault) for text, fault in edits.lines_to_fix(resume_text)
            if not any(squash(text) in done or done in squash(text) for done in touched)][:8]


def _removals(resume_text: str, jd_text: str, suggestions: List[Suggestion],
              requirements: Iterable[dict[str, Any]] = ()) -> list[Suggestion]:
    """Offer to cut bullets that still state nothing, where the entry keeps enough others."""
    entries, lines = edits.resume_entries(resume_text), resume_text.splitlines()
    kept = {}
    for entry in entries:
        bullets = sum(1 for line in lines[entry.start + 1:entry.end] if edits._strip_bullet(line.strip())[0])
        added = sum(1 for s in suggestions if s.type == "addition" and s.target == entry.title)
        cut = sum(1 for s in suggestions if s.type == "structure" and s.original
                  and s.original in "\n".join(lines[entry.start:entry.end]))
        kept[entry.title] = bullets + added - cut
    out = []
    for text, fault in _unfixed_lines(resume_text, suggestions):
        entry = next((e for e in entries if text in re.sub(r"\s+", " ", " ".join(lines[e.start:e.end]))), None)
        if entry is None or edits.names_something(text) or not fault.startswith("duty only") or kept[entry.title] <= 3:
            continue
        if (wording._stems(text) - wording._GENERIC) & wording._stems(jd_text) or job_requirements.asked_for(text, requirements):
            continue  # thin, but it is the only sign of something this job asks for
        kept[entry.title] -= 1
        out.append(Suggestion(
            id=str(uuid.uuid4()), section="Projects" if entry.section == "projects" else "Experience",
            type="structure", original=text, suggestion=f'Remove this line: "{text}"', impact="low", target=entry.title,
            reason="It names a duty without any detail, and stronger lines around it say more. "
                   "Keep it if you can add a number or a result.",
            category="redundancy", validation=SuggestionValidation(**_removal_verdict()),
        ))
    return out


# How often the judge may send a draft back while the user waits. Off by default:
# in testing a round added about 40 seconds and $0.07 without a measurable gain.
JUDGE_ROUNDS = max(0, min(3, int(os.getenv("AI_JUDGE_ROUNDS", "0") or 0)))


def _draft(resume_text: str, suggestions: List[Suggestion]) -> str:
    """The resume as it reads with everything "accept all" would accept."""
    return edits.apply_changes(resume_text, [
        s.model_copy(update={"status": "accepted"}) for s in suggestions
        if not s.needs_info and s.validation.status == "verified"])[0]


def _review(suggestions: List[Suggestion], resume_text: str, jd_text: str, answered: List[QAPair],
            checks: dict[str, Any], ctx: Optional[AIContext], faults: Iterable[str] = ()) -> List[Suggestion]:
    """Second look at the assembled draft: correct, complete or drop what a strict reader would mark down.

    Every correction goes through the same checks as a first-pass item. One
    that fails them is ignored and the earlier wording stays.
    """
    draft = _draft(resume_text, suggestions)
    todo = [*faults] + [f"{fault}: {text}" for text, fault in edits.lines_to_fix(draft)[:10]]
    todo += ai_check.lines_to_humanise(draft)
    todo += [f"{'; '.join(s.validation.messages)} ({', '.join(str(v) for f in s.validation.flags for v in f.get('values', []))}): "
             f"{s.suggestion}" for s in suggestions if s.type != "structure" and s.validation.status != "verified" and not s.needs_info][:8]
    todo += [f"answer not used yet: {qa.question} -> {qa.answer.strip()}" for qa in _unused_answers(answered, suggestions)]
    data = run_task("resume_review", {
        "draft_resume": draft,
        "job_description": jd_text,
        "candidate_material": checks["source_text"],
        "resume_entries": "\n".join(f"- {e.title}" for e in edits.resume_entries(resume_text)) or "None.",
        "unproven_terms": ", ".join(dict.fromkeys([
            *(r["name"] for r in job_requirements.unproven(checks.get("requirements"), checks["source_text"])),
            *fact_check.unproven_terms(jd_text, checks["source_text"])])) or "None.",
        "requirements": job_requirements.block(checks.get("requirements")) or "Not checked.",
        "must_fix": "\n".join(f"- {line}" for line in todo) or "None.",
    }, ctx=ctx).data

    squash = lambda value: re.sub(r"\W+", " ", value or "").casefold().strip()  # noqa: E731
    drafted, drafted_numbers = wording._stems(draft), fact_check._numbers(draft)
    skill_lines = {squash(x) for x in edits.section_text(draft, "skills").splitlines() if x.strip()}
    items = [s.model_dump() for s in suggestions]
    extra: list[dict[str, Any]] = []

    def passes(item: dict[str, Any], before: dict[str, Any]) -> bool:
        built = build_suggestions([item], **{**checks, "limit": 1})
        return bool(built) and (built[0].validation.status == "verified" or before["validation"]["status"] != "verified")

    for change in (data.get("changes") or [])[:22]:
        if not isinstance(change, dict):
            continue
        line, new = str(change.get("line") or "").strip(), str(change.get("new") or "").strip()
        base = {"section": change.get("section"), "target": change.get("target"),
                "reason": change.get("reason"), "impact": "medium"}
        is_summary = edits.section_key(str(change.get("section") or "")) == "summary"
        if line and squash(line) in skill_lines or is_summary and len(new.split()) < 20:
            continue  # skills are handled by their own step; a stub is no summary
        index = next((n for n, item in enumerate(items) if item["type"] != "structure" and (
            (is_summary and edits.section_key(item["section"]) == "summary")
            or (line and any(squash(part) == squash(line) for part in item["suggestion"].splitlines())))), None)
        if index is not None:
            item = items[index]
            if new:
                parts = [new] if is_summary else [
                    new if squash(part) == squash(line) else part for part in item["suggestion"].splitlines()]
                revised = {**item, "suggestion": "\n".join(parts)}
                if not is_summary and wording.loses_facts(line, new):
                    continue
                if passes(revised, item):
                    items[index] = revised
            elif item["type"] == "addition" and not is_summary:
                items[index] = {**item, "suggestion": ""}  # repeats another point
        elif line and new:
            extra.append({**base, "type": "rewrite", "original": line, "suggestion": new})
        elif line:
            extra.append({**base, "type": "structure", "original": line, "suggestion": "Remove", "impact": "low"})
        elif new and edits.section_key(str(change.get("section") or "")) != "skills" and (
                len(wording._stems(new) - drafted) >= 3 or fact_check._numbers(new) - drafted_numbers):
            # Only what the draft does not say anywhere yet.
            extra.append({**base, "type": "addition", "suggestion": new, "impact": "high"})
    for heading in (data.get("projects_last") or [])[:3]:
        extra.append({"type": "structure", "section": "Projects", "target": str(heading), "suggestion": "last",
                      "reason": "The projects closest to this job are read first.", "impact": "medium"})
    leave_out = data.get("leave_out")
    for name in (leave_out if isinstance(leave_out, list) else [leave_out])[:2]:
        if name and str(name).strip():
            is_entry = edits.resolve_entry(str(name), edits.resume_entries(resume_text)) is not None
            extra.append({"type": "structure", "section": "Projects" if is_entry else "Publications",
                          "target": str(name) if is_entry else None, "original": None if is_entry else str(name),
                          "suggestion": "leave out", "impact": "low",
                          "reason": "It says little for this job and takes space from the work that does."})
    return build_suggestions(items + extra, **{**checks, "limit": checks["limit"] + 4}) or suggestions


def generate_suggestions(
    resume_text: str, jd_text: str, qa_pairs: List[QAPair], ctx: Optional[AIContext] = None,
    requirements: Iterable[dict[str, Any]] = (),
) -> SuggestionsResponse:
    requirements = list(requirements or [])
    answered = [qa for qa in qa_pairs if qa.answer and len(qa.answer.strip()) > 3]
    qa_block = "\n\n".join(
        f"[Q{i + 1}] {qa.question}\n[A{i + 1}] {qa.answer.strip()}" for i, qa in enumerate(answered)
    ) or "The candidate did not answer any follow-up questions. Produce rewrites and structure suggestions only."
    facts = deterministic.resume_facts(resume_text)
    coverage = deterministic.keyword_coverage(resume_text, jd_text)
    limit = max(4, min(30, _as_int(get_settings().get("generation", {}).get("max_suggestions"), 14)))

    entries = edits.resume_entries(resume_text)
    variables = {
        "resume_text": resume_text,
        "resume_entries": "\n".join(f"- [{e.section}] {e.title}" for e in entries) or "None detected.",
        "job_description": jd_text,
        "qa_pairs": qa_block,
        "missing_skills": ", ".join(coverage["missing"]) or "None measured.",
        "requirements": job_requirements.block(requirements) or "Not checked. Work them out from the job description.",
        "detected_issues": _detected_issues_block(facts, resume_text),
        "max_suggestions": limit,
    }
    result = run_task("resume_suggestions", variables, ctx=ctx)
    # Only what the candidate says they did counts as evidence, not the tools
    # they say they have never used.
    stated = "\n".join(wording.stated_facts(qa.answer) for qa in answered)
    checks = {"resume_text": resume_text,
              "source_text": "\n".join([resume_text, stated, job_requirements.proven_names(requirements)]),
              "limit": limit, "jd_text": jd_text, "answers": stated, "requirements": requirements,
              "placed": [(qa.question, wording.stated_facts(qa.answer)) for qa in answered]}
    raw = list(result.data.get("suggestions") or [])
    suggestions = build_suggestions(raw, **checks)

    try:
        suggestions = _review(suggestions, resume_text, jd_text, answered, checks, ctx)
        left = _unused_answers(answered, suggestions)
        if left:  # the candidate took the time to write it; one more look, for these only
            suggestions = _review(suggestions, resume_text, jd_text, answered, checks, ctx, [
                f"Write a bullet under the job or project it belongs to, or put it into the thin line about the same work: "
                f"{wording.stated_facts(qa.answer)}" for qa in left])
        for _ in range(JUDGE_ROUNDS):
            verdict = judge.judge_resume(_draft(resume_text, suggestions), jd_text, checks["source_text"], ctx)
            faults = verdict.fixable_faults()
            if verdict.passed or not faults:
                break
            suggestions = _review(suggestions, resume_text, jd_text, answered, checks, ctx, faults)
    except AITaskError:
        logger.warning("The review pass failed; keeping the first draft")
    # A tool the candidate proved under another name ("GitHub Actions") is also named the way the job names it.
    drafted = _draft(resume_text, suggestions)
    tools = job_requirements.proven_tools(requirements, resume_text + "\n" + stated, drafted)
    # What the projects show but the Skills section does not say: the first place a recruiter's search looks.
    have = {t.casefold() for t in tools}
    listed = edits.section_text(drafted, "skills")
    tools += [t for t in dict.fromkeys(job_requirements.told_names(requirements, stated, listed)
                                       + job_requirements.skill_names(requirements, listed, resume_text)) if t.casefold() not in have]
    if tools:
        group = next((s.target for s in suggestions if s.type == "addition" and edits.section_key(s.section) == "skills"), None)
        suggestions = _one_skills_change(suggestions + build_suggestions([{
            "type": "addition", "section": "Skills", "target": group, "suggestion": ", ".join(tools), "impact": "high",
            "jd_keywords": tools, "reason": "The job asks for these by name. Your projects or answers show them, but your Skills section does not."}],
            **{**checks, "source_text": checks["source_text"] + "\n" + ", ".join(tools), "answers": stated + "\n" + ", ".join(tools)}))
    for text, fault in _unfixed_lines(resume_text, suggestions):
        if fault.startswith("too long") and (parts := edits.split_line(text)):
            suggestions += build_suggestions([{
                "type": "rewrite", "section": "Experience", "original": text, "suggestion": parts, "impact": "medium",
                "category": "bullet_structure", "reason": "One point per line is easier to read. Nothing is taken out."}], **checks)
    suggestions += _removals(resume_text, jd_text, suggestions, requirements)
    response = SuggestionsResponse(suggestions=suggestions, targets=[e.title for e in entries][:60])
    # Carried to the router for persistence; not part of the public schema.
    response._prompt = (result.prompt_version_id, result.prompt_label)
    return response


REWRITE_STYLES = ("concise", "technical", "achievement", "ats", "impact")


def rewrite_sentence(
    *, original: str, section: str, style: str, supporting_context: str, jd_text: str,
    previous_attempt: str, source_text: str, ctx: Optional[AIContext] = None,
) -> dict[str, Any]:
    """Regenerate one suggestion in a style. Returns text + validation."""
    style = style if style in REWRITE_STYLES else "concise"
    result = run_task(
        "sentence_rewrite",
        {
            "section": section or "Experience",
            "original_text": original,
            "supporting_context": supporting_context or "None.",
            "job_description": jd_text or "Not provided.",
            "style": style,
            "previous_attempt": previous_attempt or "None.",
        },
        ctx=ctx,
        use_cache=False,
    )
    text = wording.polish(str(result.data.get("suggestion") or ""), source_text)
    needs_info = result.data.get("needs_info")
    needs_info = str(needs_info).strip()[:1000] if isinstance(needs_info, str) and needs_info.strip() else None
    verdict = fact_check.check_suggestion(
        suggestion_type="rewrite", original=original, suggested=text,
        source_text=source_text, needs_info=needs_info,
    )
    if verdict["status"] == "rejected":
        raise AITaskError("The rewrite did not change the sentence.", "invalid_output")
    return {
        "suggestion": text[:8000],
        "reason": str(result.data.get("reason") or "").strip()[:2000],
        "jd_keywords": [str(k).strip()[:60] for k in result.data.get("jd_keywords") or [] if str(k).strip()][:12],
        "needs_info": needs_info,
        "style": style,
        "validation": verdict,
        "prompt": (result.prompt_version_id, result.prompt_label),
    }


# ---------------------------------------------------------------------------
# Resume Roast
# ---------------------------------------------------------------------------
_ROAST_TONE_INSTRUCTIONS = {
    "smooth": (
        "Tone: Smooth. Calm, encouraging, and professional, like a supportive career coach. "
        "Explain each issue constructively and lead with what to fix, not how bad it is. "
        "No sarcasm, no jokes."
    ),
    "funny": (
        "Tone: Funny. Playful, witty, and a little sarcastic - like a sharp friend who roasts "
        "the resume, not the person. Every joke must be immediately followed by a genuine, "
        "usable improvement. Keep it lighthearted, never mean."
    ),
    "brutal": (
        "Tone: Brutal. Serious, sharp, and deliberately uncompromising about vague statements, "
        "unsupported claims, weak impact, and poor formatting. Direct, no sugar-coating, no "
        "filler praise. The target is always the resume's content - never the candidate's "
        "identity, intelligence, or worth as a person."
    ),
}


def generate_roast(resume_text: str, mode: str, ctx: Optional[AIContext] = None) -> RoastResponse:
    tone = _ROAST_TONE_INSTRUCTIONS.get(mode, _ROAST_TONE_INSTRUCTIONS["funny"])
    data = run_task(
        "resume_roast", {"resume_text": resume_text, "tone_instructions": tone}, ctx=ctx
    ).data

    findings = []
    for f in (data.get("findings") or [])[:20]:
        if not isinstance(f, dict):
            continue
        if f.get("severity") not in _VALID_IMPACT:
            f["severity"] = "medium"
        f.setdefault("roast_line", "")
        try:
            findings.append(RoastFinding(**{
                k: str(f.get(k) or "")[:1000 if k != "roast_line" else 600]
                for k in ("excerpt", "problem", "suggestion", "roast_line")
            }, severity=f["severity"]))
        except Exception:
            continue

    return RoastResponse(
        mode=mode,
        overall_score=max(0, min(100, _as_int(data.get("overall_score"), 50))),
        verdict=str(data.get("verdict", ""))[:2000],
        findings=findings,
        priority_plan=[str(p)[:500] for p in data.get("priority_plan", []) if p][:5],
    )


# ---------------------------------------------------------------------------
# 4. Updated scores after accepted suggestions
# ---------------------------------------------------------------------------
def _final_text(s: Suggestion) -> str:
    return (s.edited_text or s.suggestion or "").strip()


def calculate_updated_scores(
    resume_text: str,
    jd_text: str,
    accepted_suggestions: List[Suggestion],
    analysis_breakdown: Optional[dict[str, Any]] = None,
    ctx: Optional[AIContext] = None,
) -> dict:
    """Scores for the improved resume.

    With the rubric breakdown from the original analysis this is pure Python
    (no model call). The model-based scorer only runs for requests that do
    not carry a breakdown.
    """
    content = [s for s in accepted_suggestions if s.type != "structure"]
    if analysis_breakdown:
        rescored = deterministic.rescore_with_changes(
            analysis_breakdown, resume_text, jd_text,
            [_final_text(s) for s in content],
            [s.original for s in content if s.original],
            edits.apply_changes(resume_text, accepted_suggestions)[0],
        )
        if rescored is not None:
            return rescored

    accepted_block = "\n".join(f"[{s.section}] {_final_text(s)}" for s in content) or "(none)"
    data = run_task(
        "score_update",
        {"resume_text": resume_text, "job_description": jd_text, "accepted_improvements": accepted_block},
        ctx=ctx,
    ).data
    return {
        "updated_ats_score": max(0, min(100, _as_int(data.get("updated_ats_score"), 0))),
        "updated_match_score": max(0, min(100, _as_int(data.get("updated_match_score"), 0))),
    }


# ---------------------------------------------------------------------------
# 5. LaTeX resume
# ---------------------------------------------------------------------------
def _accepted_block(accepted: List[Suggestion]) -> str:
    lines: list[str] = []
    for s in accepted:
        text = _final_text(s)
        if not text:
            continue
        if s.type == "structure":
            lines.append(f"[{s.section}] STRUCTURE: {text}")
        elif s.original:
            lines.append(f"[{s.section}] REPLACE: {s.original}\n    WITH: {text}")
        else:
            lines.append(f"[{s.section}{' / ' + s.target if s.target else ''}] ADD: {text}")
    return "\n".join(lines) or "None."


def resume_source_text(resume_text: str, accepted_suggestions: List[Suggestion]) -> str:
    """Everything a generated resume is allowed to contain."""
    return resume_text + "\n" + "\n".join(_final_text(s) for s in accepted_suggestions)


def resume_integrity_warnings(latex: str, resume_text: str,
                              accepted_suggestions: List[Suggestion]) -> List[str]:
    """Statements the user's material does not support, and approved points gone astray."""
    edited_resume, _ = edits.apply_changes(resume_text, accepted_suggestions)
    return fact_check.unsupported_resume_content(
        latex, resume_source_text(resume_text, accepted_suggestions)
    ) + edits.placement_problems(latex, resume_text, accepted_suggestions) + [
        f"Left out of this version: {item}" for item in _left_out(latex, edited_resume)
    ]


def _left_out(latex: str, edited_resume: str) -> List[str]:
    """Whole lines first, then single figures, names and contact details."""
    lines = edits.missing_content(latex, edited_resume)
    return lines + [item for item in resume_facts.lost_facts(latex, edited_resume)
                    if not any(line.split("] ", 1)[-1][:60] in item for line in lines)]


# The compiler scales a full page to fit, so nothing has to be cut here.
_ONE_PAGE_NOTE = "1 page. Do not shorten or leave out anything to reach it: the page is scaled to fit afterwards."


def generate_latex_resume(
    resume_text: str,
    accepted_suggestions: List[Suggestion],
    template_id: str,
    target_pages: int = None,
    ctx: Optional[AIContext] = None,
) -> str:
    tmpl = get_template(template_id)
    preamble = tmpl["preamble"]

    if target_pages == 1:
        page_note = _ONE_PAGE_NOTE
    elif target_pages == 2:
        page_note = "Use up to 2 pages. Keep every real detail; do not pad with invented content."
    else:
        page_note = {
            "1": _ONE_PAGE_NOTE,
            "2": "Use up to 2 pages. Keep every real detail; do not pad with invented content.",
            "1-2": "Use as many pages as the content requires (1 or 2).",
        }.get(tmpl["pages"], "")

    # Approved edits are applied here, in code; the model only typesets.
    edited_resume, remaining = edits.apply_changes(resume_text, accepted_suggestions)
    variables = {
        "preamble": preamble,
        "template_instructions": tmpl["instructions"],
        "page_requirement": page_note,
        "resume_text": edited_resume,
        "accepted_improvements": _accepted_block(remaining),
        "corrections": "",
    }

    def _generate(use_cache: bool = True) -> str:
        text = strip_fences(run_task("latex_generation", variables, ctx=ctx, use_cache=use_cache).text)
        # Drop anything the model emitted before the document body.
        if "\\begin{document}" in text:
            text = text[text.index("\\begin{document}"):]
        return text

    body = _generate()
    # Final validation (deterministic): the document may only contain what is
    # in the resume or an approved change. One corrective re-ask is allowed.
    source = resume_source_text(resume_text, accepted_suggestions)
    unsupported = fact_check.unsupported_resume_content(body, source)
    misplaced = edits.placement_problems(body, resume_text, accepted_suggestions)
    # Small losses (a grade, half a bullet) go straight back in; no second call needed.
    body = resume_facts.restore(body, edited_resume)
    dropped = _left_out(body, edited_resume)
    if unsupported or misplaced or dropped:
        notes = []
        if dropped:
            notes.append("CORRECTION REQUIRED - a previous draft left out this real content. Include all of it:\n"
                         + "\n".join(f"- {item}" for item in dropped))
        if unsupported:
            notes.append(
                "CORRECTION REQUIRED - a previous draft contained statements that are NOT in the "
                "resume data or the approved changes. Do not include them or anything like them:\n"
                + "\n".join(f"- {item}" for item in unsupported)
            )
        if misplaced:
            notes.append("CORRECTION REQUIRED - fix the position of these points:\n"
                         + "\n".join(f"- {item}" for item in misplaced))
        variables["corrections"] = "\n\n".join(notes)
        try:
            retry = resume_facts.restore(_generate(use_cache=False), edited_resume)
        except AITaskError:
            retry = None
        if retry and (
            len(fact_check.unsupported_resume_content(retry, source))
            + len(edits.placement_problems(retry, resume_text, accepted_suggestions))
            + len(_left_out(retry, edited_resume))
        ) < len(unsupported) + len(misplaced) + len(dropped):
            body = retry

    body = edits.drop_invented_dates(body, edited_resume)
    body = edits.tidy_layout(edits.drop_repeated_places(edits.drop_empty_links(body, resume_text)))

    # The preamble is injected in Python - guaranteed correct every time.
    # The mark tells the compiler to check that the PDF really is one page.
    one_page = target_pages == 1 or (target_pages is None and tmpl["pages"] == "1")
    full_latex = preamble.strip() + "\n" + (ONE_PAGE_MARK + "\n" if one_page else "") + edits.printable_bars(body.strip())

    # Invisible 1pt white watermark before \end{document} so a re-uploaded
    # RezJd resume can be recognised. Needs a color package; skipped when the
    # preamble has none (the watermark itself would otherwise break the compile).
    from app.services.extractor import REZJD_WATERMARK

    has_color_pkg = (
        "\\usepackage{xcolor}" in full_latex
        or "\\usepackage{color}" in full_latex
        or "\\usepackage[usenames,dvipsnames]{color}" in full_latex
    )
    watermark_tex = (
        "\n% RezJd watermark\n"
        # Takes no room, so it can never push a full page onto a second one.
        "\\par\\nobreak\\vbox to 0pt{\\vss\\hbox to 0pt{\\color{white}\\fontsize{1pt}{1pt}\\selectfont"
        f"\\mbox{{{REZJD_WATERMARK}}}"
        "\\hss}}\n"
    )
    if "\\end{document}" in full_latex and has_color_pkg:
        full_latex = full_latex.replace("\\end{document}", watermark_tex + "\\end{document}", 1)

    return full_latex


# ---------------------------------------------------------------------------
# 6. LaTeX repair
# ---------------------------------------------------------------------------
async def repair_latex(error_log: str, broken_source: str) -> str:
    """Return corrected LaTeX for a compile failure (called by the compiler)."""
    import asyncio

    result = await asyncio.to_thread(
        run_task, "latex_repair", {"error_log": error_log, "latex_source": broken_source}
    )
    return strip_fences(result.text)
