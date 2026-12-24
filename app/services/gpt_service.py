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
import uuid
from typing import Iterable, Any, List, Optional

from fastapi import HTTPException
from openai import OpenAI

from app.ai import ai_check, deterministic, facts as resume_facts, edits, fact_check, judge, style as wording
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

    breakdown = deterministic.aggregate_scores(data.get("ats"), data.get("match"), facts, coverage)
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
        breakdown={k: breakdown[k] for k in ("ats", "match", "ats_max", "match_max", "measured")},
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
def generate_questions(
    gaps: List[str], resume_text: str, jd_text: str, ctx: Optional[AIContext] = None
) -> QuestionsResponse:
    max_questions = _as_int(get_settings().get("generation", {}).get("max_questions"), 8)
    max_questions = max(3, min(11, max_questions))
    data = run_task(
        "question_generation",
        {
            "gaps": "\n".join(f"[{i + 1}] {g}" for i, g in enumerate(gaps)),
            "resume_text": resume_text,
            "job_description": jd_text,
            "max_questions": max_questions,
        },
        ctx=ctx,
    ).data

    entries = edits.resume_entries(resume_text)
    details: list[QuestionDetail] = []
    weak: list[QuestionDetail] = []
    for item in data.get("questions") or []:
        if isinstance(item, dict):
            text = str(item.get("question") or "").strip()
            why = str(item.get("why") or "").strip()
            optional = bool(item.get("optional", False))
            about = str(item.get("about") or "")
        else:
            text, why, optional, about = str(item).strip(), "", False, ""
        if text:
            text = wording.plain_question(text)
            entry = edits.resolve_entry(about, entries) or edits.entry_named_in(text, entries)
            if re.search(r"\banywhere\b", text, re.I):
                entry = None  # the answer may belong to any project, so it must not be tied to one
            if any(wording.same_question(text, d.question) for d in details + weak):
                continue
            detail = QuestionDetail(question=text[:1000], why=why[:600], optional=optional,
                                    about=entry.title if entry else None)
            # A figure the resume does not have would put words in the candidate's mouth.
            invented = fact_check._numbers(text) - fact_check._numbers(resume_text + " " + " ".join(gaps))
            (weak if invented or wording.weak_question(text) else details).append(detail)
    # A weak question is only better than having almost none.
    details = (details + weak[:max(0, 3 - len(details))])[:max_questions]
    if not details:
        raise AITaskError("Question generation returned no questions.", "invalid_output")
    return QuestionsResponse(questions=[d.question for d in details], details=details)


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
        lines = [x.strip() for x in str(item.get("suggestion") or "").splitlines() if x.strip()] \
            if isinstance(item, dict) else []
        single = (len(lines) < 2 or item.get("type") != "addition" or item.get("original")
                  or edits.section_key(str(item.get("section") or "")) in ("summary", "skills"))
        out += [item] if single else [{**item, "suggestion": line} for line in lines]
    return out


def build_suggestions(
    raw_items: list[Any], *, resume_text: str, source_text: str, limit: int,
    jd_text: str = "", answers: str = "",
) -> list[Suggestion]:
    """Turn raw model items into validated suggestions (drops unusable ones)."""
    entries = edits.resume_entries(resume_text)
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
            text = wording.drop_borrowed_field(text, source_text, jd_text)
        if kind == "rewrite" and not is_summary:
            low = original.casefold()
            weak = any(w[:80] in low or low in w for w in weak_texts)
            if wording.rewrite_problem(original, text, jd_text=jd_text, answers=answers, weak_opener=weak):
                continue
        if kind == "addition" and wording.is_skill_list(text):
            section = "Skills"
        if kind == "addition" and edits.section_key(section) == "skills":
            target = edits.skill_category(target, resume_text)
            text = ", ".join(s.strip(" .") for s in text.split(",")
                             if s.strip(" .") and wording.is_backed(s, source_text) and not re.search(rf"(?<![\w]){re.escape(s.strip(' .'))}(?![\w])", skills_text, re.I))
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
            if any(len(wording._stems(text) & line) >= 0.75 * max(1, len(wording._stems(text))) for line in bullets):
                continue  # the resume already says this
            unplaced = entry is None and bool(entries) and edits.section_key(section) in edits.ENTRY_SECTIONS
        needs_info = item.get("needs_info")
        needs_info = str(needs_info).strip()[:1000] if isinstance(needs_info, str) and needs_info.strip() else None
        verdict = fact_check.check_suggestion(
            suggestion_type="addition" if is_summary else kind, original=original, suggested=text,
            source_text=source_text, needs_info=needs_info,
        )
        if is_summary and verdict["status"] != "verified":
            # One job term nobody proved ("D2C") must not cost the whole summary.
            trimmed = text
            for term in fact_check.unproven_terms(jd_text, source_text):
                trimmed = re.sub(rf"\b{re.escape(term)}\s+(?=\w)", "", trimmed)
            if trimmed != text:
                again = fact_check.check_suggestion(suggestion_type="addition", original=original, suggested=trimmed,
                                                    source_text=source_text, needs_info=needs_info)
                if again["status"] == "verified":
                    text, verdict = trimmed, again
        if verdict["status"] == "rejected":
            continue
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
            target=target if kind != "rewrite" else None,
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
    # What the candidate told us comes first, then by impact.
    out.sort(key=lambda s: (s.type == "structure", s.type != "addition", _IMPACT_ORDER[s.impact]))
    return out[:limit]


def _unused_answers(answered: List[QAPair], suggestions: List[Suggestion]) -> List[QAPair]:
    """Answers that state a fact no suggestion picked up."""
    used = [wording._stems(s.suggestion) for s in suggestions
            if s.type != "structure" and edits.section_key(s.section) != "summary"]
    unused = []
    for qa in answered:
        facts = wording._stems(wording.stated_facts(qa.answer))
        if len(facts) >= 4 and not any(len(facts & text) >= min(4, len(facts) * 0.4) for text in used):
            unused.append(qa)
    return unused


def _unfixed_lines(resume_text: str, suggestions: List[Suggestion]) -> list[tuple[str, str]]:
    """Weak bullets that no rewrite or removal touches."""
    squash = lambda value: re.sub(r"\W+", " ", value or "").casefold().strip()  # noqa: E731
    touched = [squash(s.original) for s in suggestions if s.original]
    return [(text, fault) for text, fault in edits.lines_to_fix(resume_text)
            if not any(squash(text) in done or done in squash(text) for done in touched)][:8]


def _removals(resume_text: str, jd_text: str, suggestions: List[Suggestion]) -> list[Suggestion]:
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
        if entry is None or not fault.startswith("duty only") or kept[entry.title] <= 3:
            continue
        if len(wording._stems(text) & wording._stems(jd_text)) >= 2:
            continue  # thin, but it is the only sign of something this job asks for
        kept[entry.title] -= 1
        out.append(Suggestion(
            id=str(uuid.uuid4()), section="Projects" if entry.section == "projects" else "Experience",
            type="structure", original=text, suggestion=f'Remove this line: "{text}"', impact="low",
            reason="It names a duty without any detail, and stronger lines around it say more. "
                   "Keep it if you can add a number or a result.",
            category="redundancy", validation=SuggestionValidation(status="verified", flags=[], messages=[]),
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
    todo += [f"answer not used yet: {qa.question} -> {qa.answer.strip()}" for qa in _unused_answers(answered, suggestions)]
    data = run_task("resume_review", {
        "draft_resume": draft,
        "job_description": jd_text,
        "candidate_material": checks["source_text"],
        "resume_entries": "\n".join(f"- {e.title}" for e in edits.resume_entries(resume_text)) or "None.",
        "unproven_terms": ", ".join(fact_check.unproven_terms(jd_text, checks["source_text"])) or "None.",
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
    return build_suggestions(items + extra, **{**checks, "limit": checks["limit"] + 8}) or suggestions


def generate_suggestions(
    resume_text: str, jd_text: str, qa_pairs: List[QAPair], ctx: Optional[AIContext] = None
) -> SuggestionsResponse:
    answered = [qa for qa in qa_pairs if qa.answer and len(qa.answer.strip()) > 3]
    qa_block = "\n\n".join(
        f"[Q{i + 1}] {qa.question}\n[A{i + 1}] {qa.answer.strip()}" for i, qa in enumerate(answered)
    ) or "The candidate did not answer any follow-up questions. Produce rewrites and structure suggestions only."
    facts = deterministic.resume_facts(resume_text)
    coverage = deterministic.keyword_coverage(resume_text, jd_text)
    limit = max(4, min(30, _as_int(get_settings().get("generation", {}).get("max_suggestions"), 18)))

    entries = edits.resume_entries(resume_text)
    variables = {
        "resume_text": resume_text,
        "resume_entries": "\n".join(f"- [{e.section}] {e.title}" for e in entries) or "None detected.",
        "job_description": jd_text,
        "qa_pairs": qa_block,
        "missing_skills": ", ".join(coverage["missing"]) or "None measured.",
        "detected_issues": _detected_issues_block(facts, resume_text),
        "max_suggestions": limit,
    }
    result = run_task("resume_suggestions", variables, ctx=ctx)
    # Only what the candidate says they did counts as evidence, not the tools
    # they say they have never used.
    stated = "\n".join(wording.stated_facts(qa.answer) for qa in answered)
    checks = {"resume_text": resume_text, "source_text": resume_text + "\n" + stated,
              "limit": limit, "jd_text": jd_text, "answers": stated}
    raw = list(result.data.get("suggestions") or [])
    suggestions = build_suggestions(raw, **checks)

    try:
        suggestions = _review(suggestions, resume_text, jd_text, answered, checks, ctx)
        for _ in range(JUDGE_ROUNDS):
            verdict = judge.judge_resume(_draft(resume_text, suggestions), jd_text, checks["source_text"], ctx)
            faults = verdict.fixable_faults()
            if verdict.passed or not faults:
                break
            suggestions = _review(suggestions, resume_text, jd_text, answered, checks, ctx, faults)
    except AITaskError:
        logger.warning("The review pass failed; keeping the first draft")
    suggestions += _removals(resume_text, jd_text, suggestions)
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
