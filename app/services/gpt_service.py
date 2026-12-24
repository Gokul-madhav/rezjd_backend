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
import uuid
from typing import Any, List, Optional

from fastapi import HTTPException
from openai import OpenAI

from app.ai import deterministic, edits, fact_check, style as wording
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
    for item in data.get("questions") or []:
        if isinstance(item, dict):
            text = str(item.get("question") or "").strip()
            why = str(item.get("why") or "").strip()
            optional = bool(item.get("optional", False))
            about = str(item.get("about") or "")
        else:
            text, why, optional, about = str(item).strip(), "", False, ""
        if text:
            entry = edits.resolve_entry(about, entries)
            details.append(QuestionDetail(question=text[:1000], why=why[:600], optional=optional,
                                          about=entry.title if entry else None))
    details = details[:max_questions]
    if not details:
        raise AITaskError("Question generation returned no questions.", "invalid_output")
    return QuestionsResponse(questions=[d.question for d in details], details=details)


# ---------------------------------------------------------------------------
# 3. Suggestions (rewrites + grounded additions + structure)
# ---------------------------------------------------------------------------
_VALID_TYPES = {"rewrite", "addition", "structure"}
_VALID_IMPACT = {"high", "medium", "low"}
_IMPACT_ORDER = {"high": 0, "medium": 1, "low": 2}


def _detected_issues_block(facts: dict[str, Any]) -> str:
    lines: list[str] = []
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


def build_suggestions(
    raw_items: list[Any], *, resume_text: str, source_text: str, limit: int,
    jd_text: str = "", answers: str = "",
) -> list[Suggestion]:
    """Turn raw model items into validated suggestions (drops unusable ones)."""
    entries = edits.resume_entries(resume_text)
    weak_texts = [w["text"].casefold() for w in deterministic.resume_facts(resume_text)["weak_openers"]]
    out: list[Suggestion] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("suggestion") or "").strip()
        original = item.get("original")
        original = str(original).strip() if isinstance(original, str) and original.strip() else None
        kind = item.get("type") if item.get("type") in _VALID_TYPES else ("rewrite" if original else "addition")
        if kind == "rewrite" and not original:
            kind = "addition"
        if kind == "addition" and original:
            # New facts merged into an existing bullet replace that bullet.
            kind = "rewrite" if fact_check.original_is_from_resume(original, resume_text) else kind
            original = original if kind == "rewrite" else None
        # A "rewrite" must rewrite something that is really in the resume.
        if kind == "rewrite" and not fact_check.original_is_from_resume(original, resume_text):
            continue
        if kind == "structure" and edits.is_already_first(text, entries):
            continue
        section = str(item.get("section") or "Experience").strip()[:100] or "Experience"
        target = str(item.get("target") or "").strip()[:300] or None
        if kind != "structure":
            text = wording.polish(text, source_text)
            if wording.is_not_resume_text(text):
                continue
        if kind == "rewrite":
            low = original.casefold()
            weak = any(w[:80] in low or low in w for w in weak_texts)
            if wording.rewrite_problem(original, text, jd_text=jd_text, answers=answers, weak_opener=weak):
                continue
        if kind == "addition" and wording.is_skill_list(text):
            section = "Skills"
        if kind == "addition" and edits.section_key(section) == "skills":
            target = edits.skill_category(target, resume_text)
        unplaced = False
        if kind == "addition" and edits.section_key(section) != "skills":
            # The heading decides the section, so a project's bullet can never
            # be filed under Experience.
            entry = edits.resolve_entry(target, entries)
            target = entry.title if entry else None
            if entry:
                section = "Projects" if entry.section == "projects" else "Experience"
            unplaced = entry is None and bool(entries) and edits.section_key(section) in edits.ENTRY_SECTIONS
        needs_info = item.get("needs_info")
        needs_info = str(needs_info).strip()[:1000] if isinstance(needs_info, str) and needs_info.strip() else None
        verdict = fact_check.check_suggestion(
            suggestion_type=kind, original=original, suggested=text,
            source_text=source_text, needs_info=needs_info,
        )
        if verdict["status"] == "rejected":
            continue
        if unplaced:
            verdict["status"] = "needs_confirmation"
            verdict["flags"].append({"code": "placement_unclear", "values": []})
            verdict["messages"].append(fact_check._FLAG_MESSAGES["placement_unclear"])
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        keywords = [str(k).strip()[:60] for k in item.get("jd_keywords") or [] if str(k).strip()][:12]
        evidence = item.get("evidence")
        out.append(Suggestion(
            id=str(uuid.uuid4()),
            section=section,
            target=target if kind == "addition" else None,
            original=original[:8000] if original else None,
            suggestion=text[:8000],
            reason=str(item.get("reason") or "").strip()[:2000],
            impact=item.get("impact") if item.get("impact") in _VALID_IMPACT else "medium",
            type=kind,
            category=str(item.get("category") or "").strip()[:60] or None,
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
    used = [wording._stems(s.suggestion) for s in suggestions if s.type != "structure"]
    unused = []
    for qa in answered:
        facts = wording._stems(wording.stated_facts(qa.answer))
        if len(facts) >= 4 and not any(len(facts & text) >= min(4, len(facts) * 0.4) for text in used):
            unused.append(qa)
    return unused


def generate_suggestions(
    resume_text: str, jd_text: str, qa_pairs: List[QAPair], ctx: Optional[AIContext] = None
) -> SuggestionsResponse:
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
        "detected_issues": _detected_issues_block(facts),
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

    unused = _unused_answers(answered, suggestions)
    if unused:
        # One follow-up for the answers the first pass skipped.
        try:
            extra = run_task("resume_suggestions", {
                **variables,
                "qa_pairs": "\n\n".join(f"[Q{i + 1}] {qa.question}\n[A{i + 1}] {qa.answer.strip()}"
                                        for i, qa in enumerate(unused)),
                "detected_issues": "Do step 1 only: one addition for each answer above. No rewrites.",
                "max_suggestions": len(unused),
            }, ctx=ctx)
            suggestions = build_suggestions(list(extra.data.get("suggestions") or []) + raw, **checks)
        except AITaskError:
            logger.warning("Follow-up for %d unused answer(s) failed", len(unused))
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
    return fact_check.unsupported_resume_content(
        latex, resume_source_text(resume_text, accepted_suggestions)
    ) + edits.placement_problems(latex, resume_text, accepted_suggestions) + [
        f"Left out of this version: {item}" for item in edits.missing_content(latex, resume_text)
    ]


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
        page_note = "Keep the resume to EXACTLY 1 page. Condense bullets if needed."
    elif target_pages == 2:
        page_note = "Use up to 2 pages. Keep every real detail; do not pad with invented content."
    else:
        page_note = {
            "1": "Keep the resume to EXACTLY 1 page. Condense bullets if needed.",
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
    dropped = edits.missing_content(body, edited_resume)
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
            retry = _generate(use_cache=False)
        except AITaskError:
            retry = None
        if retry and (
            len(fact_check.unsupported_resume_content(retry, source))
            + len(edits.placement_problems(retry, resume_text, accepted_suggestions))
            + len(edits.missing_content(retry, edited_resume))
        ) < len(unsupported) + len(misplaced) + len(dropped):
            body = retry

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
        "\\begingroup\\color{white}\\fontsize{1pt}{1pt}\\selectfont"
        f"\\mbox{{{REZJD_WATERMARK}}}"
        "\\endgroup\n"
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
