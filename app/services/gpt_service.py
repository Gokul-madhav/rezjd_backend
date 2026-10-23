"""
All GPT interactions are centralised here.
"""
import json
import logging
import uuid
from typing import List

from fastapi import HTTPException

from openai import OpenAI

from app.config import (
    OPENAI_API_KEY,
    OPENAI_TIMEOUT_SECONDS,
    OPENAI_MAX_RETRIES,
    MODEL_ANALYZE,
    MODEL_QUESTIONS,
    MODEL_SUGGESTIONS,
    MODEL_SCORES,
    MODEL_LATEX,
    MODEL_LATEX_REPAIR,
)

from app.models import (
    AnalyzeResponse,
    QAPair,
    QuestionsResponse,
    Suggestion,
    SuggestionsResponse,
)

logger = logging.getLogger(__name__)

client = None


def _get_client():
    """
    Lazily build the OpenAI client.

    The client is created on first use instead of at import time so the API
    can boot (and serve non-GPT endpoints such as LaTeX -> PDF compilation)
    even when no OPENAI_API_KEY is configured.

    A bounded timeout and a small retry count keep a hung provider from tying
    up a request indefinitely.  The SDK retries only idempotent transport
    failures; application-level retries stay explicit in the routers.
    """
    global client
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="AI features are temporarily unavailable.",
        )
    if client is None:
        client = OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=float(OPENAI_TIMEOUT_SECONDS),
            max_retries=OPENAI_MAX_RETRIES,
        )
    return client


def _chat(system: str, user: str, model: str, temperature: float = 0.3) -> str:
    response = _get_client().chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    content = response.choices[0].message.content or ""
    return content.strip()


# ---------------------------------------------------------------------------
# 1. Analyse resume vs JD
# ---------------------------------------------------------------------------
def _validate_resume_and_jd(resume_text: str, jd_text: str) -> None:
    """
    Phase 1: Lightweight pre-check that both inputs are actually a resume
    and a job description. Raises HTTPException(422) with a clear message
    if either input fails validation.
    """
    system = (
        "You are a document classifier. "
        "Respond ONLY with valid JSON — no extra text, no markdown fences."
    )
    user = f"""
Classify each of the two documents below.

DOCUMENT A:
{resume_text[:3000]}

DOCUMENT B:
{jd_text[:3000]}

For each document decide:
- is_resume: true if Document A looks like a professional resume / CV
  (contains personal details, work experience, education, skills section, etc.)
- is_jd: true if Document B looks like a job description / job posting
  (contains role title, responsibilities, qualifications, requirements, etc.)
- resume_confidence: integer 0-100 — how confident you are Document A is a resume
- jd_confidence: integer 0-100 — how confident you are Document B is a job description
- resume_reason: one-sentence reason for your classification of Document A
- jd_reason: one-sentence reason for your classification of Document B

Return JSON:
{{
  "is_resume": <bool>,
  "is_jd": <bool>,
  "resume_confidence": <int 0-100>,
  "jd_confidence": <int 0-100>,
  "resume_reason": "<string>",
  "jd_reason": "<string>"
}}
"""
    raw = _chat(system, user, model=MODEL_ANALYZE, temperature=0.0)
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        result = json.loads(raw.strip())
    except json.JSONDecodeError:
        # If we can't even parse the validation response, pass through
        # (don't block the user on a classifier failure)
        return

    errors = []
    if not result.get("is_resume") or result.get("resume_confidence", 100) < 40:
        errors.append(
            f"The uploaded resume does not appear to be a valid resume/CV. "
            f"Reason: {result.get('resume_reason', 'Unknown')}. "
            f"Please upload a proper resume document."
        )
    if not result.get("is_jd") or result.get("jd_confidence", 100) < 40:
        errors.append(
            f"The job description provided does not appear to be a valid job posting. "
            f"Reason: {result.get('jd_reason', 'Unknown')}. "
            f"Please paste a real job description."
        )
    if errors:
        raise HTTPException(status_code=422, detail=" | ".join(errors))


def analyze_resume_jd(
    resume_text: str,
    jd_text: str,
    is_rezjd_generated: bool = False,
) -> AnalyzeResponse:
    # ------------------------------------------------------------------
    # Phase 1 — Validate inputs before spending tokens on scoring
    # ------------------------------------------------------------------
    _validate_resume_and_jd(resume_text, jd_text)

    # ------------------------------------------------------------------
    # Phase 2 — Score with a structured chain-of-thought rubric
    # ------------------------------------------------------------------
    system = (
        "You are a strict, senior ATS evaluator and resume coach with 15 years of experience. "
        "You score resumes with ruthless honesty — you never inflate scores. "
        "You always reason step-by-step through a scoring rubric before giving final numbers. "
        "Respond ONLY with valid JSON matching the schema provided."
    )

    if is_rezjd_generated:
        score_guidance = """
SCORING CONTEXT — REZJD-OPTIMISED RESUME:
This resume was already professionally tailored by the RezJd platform.
If it is well-structured, keyword-rich, and closely matches the JD it should score 75-95.
Do NOT discount scores artificially. Still surface any remaining gaps."""
        ats_anchor      = "Expected range for a RezJd-optimised resume: 70-95."
        match_anchor    = "Expected range for a RezJd-tailored resume: 70-95."
    else:
        score_guidance = """
SCORING CONTEXT — UNOPTIMISED RESUME:
Score strictly and honestly, exactly as a real enterprise ATS would.
Most unoptimised resumes score 20-55 on ats_score.
Most candidates score 25-60 on match_score against a specific JD.
Only award 70+ if there is genuinely strong evidence — not as encouragement."""
        ats_anchor      = "Typical unoptimised range: 20-55. Only go above 60 with strong evidence."
        match_anchor    = "Typical unoptimised range: 25-60. Only go above 65 with strong evidence."

    user = f"""
You will score the resume below against the job description using a strict rubric.
Follow EVERY step in order before writing the final JSON.

=== RESUME ===
{resume_text}

=== JOB DESCRIPTION ===
{jd_text}

{score_guidance}

---
STEP 1 — ATS FORMAT AUDIT (think silently, then record sub-scores):
  A) Section headings clearly labelled (Summary/Objective, Experience, Education, Skills)? [0-15]
  B) No tables, text boxes, columns, or graphics that break ATS parsers? [0-10]
  C) Consistent date formatting and bullet structure? [0-10]
  D) Quantified achievements with metrics (%, $, numbers)? [0-20]
  E) Relevant keywords present (extracted from JD)? [0-25]
  F) No spelling / grammar errors? [0-10]
  G) Contact info present (email, phone, LinkedIn/GitHub)? [0-10]
  ats_score = sum of A-G  ({ats_anchor})

STEP 2 — JD MATCH AUDIT (think silently, then record sub-scores):
  A) Required hard skills coverage (tools, languages, platforms listed in JD)? [0-30]
  B) Required soft skills / domain knowledge coverage? [0-15]
  C) Years-of-experience alignment with JD requirements? [0-20]
  D) Seniority level alignment (junior/mid/senior match)? [0-15]
  E) Industry / domain knowledge match? [0-10]
  F) Certifications or education requirements met? [0-10]
  match_score = sum of A-F  ({match_anchor})

STEP 3 — EXHAUSTIVE GAP IDENTIFICATION:
Systematically go through EVERY requirement stated in the JD, category by category.
For EACH requirement below, decide: is it clearly present AND adequately demonstrated in the resume?
If NO (absent, vague, or undersold) → add it to the gaps list.
Do NOT skip any requirement. Do NOT group multiple gaps into one string.

Categories to sweep in order:
  3a) Hard technical skills (languages, frameworks, libraries, tools, platforms)
  3b) Cloud / infrastructure / DevOps tools
  3c) Databases and data technologies
  3d) Methodologies (Agile, Scrum, TDD, CI/CD, etc.)
  3e) Domain knowledge (industry-specific knowledge the JD requires)
  3f) Soft skills explicitly named in the JD (e.g. "strong communication", "cross-functional collaboration")
  3g) Certifications, licences, or compliance requirements
  3h) Education level or field of study
  3i) Years of experience requirements (overall and per-technology)
  3j) Specific responsibilities or deliverables the JD expects but the resume doesn't show
  3k) Any other explicit requirement not captured above

Rules:
- Be specific: "No mention of Kubernetes pod autoscaling" not "missing Kubernetes"
- Only list genuine gaps — do NOT invent gaps for things the resume DOES cover
- There is NO upper limit on the number of gaps; list every single unmet requirement
- Minimum: at least 1 gap (even an optimised resume will have something)

STEP 4 — SUMMARIES:
Write a 2-3 sentence resume_summary and a 2-3 sentence jd_summary.

STEP 5 — OUTPUT:
Return ONLY this JSON (no other text, no markdown fences):
{{
  "ats_score": <integer 0-100>,
  "match_score": <integer 0-100>,
  "gaps": [<ALL unmet requirement strings — no upper limit>],
  "resume_summary": "<2-3 sentences>",
  "jd_summary": "<2-3 sentences>"
}}
"""
    raw = _chat(system, user, model=MODEL_ANALYZE, temperature=0.1)
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    data = json.loads(raw.strip())
    return AnalyzeResponse(**data)


# ---------------------------------------------------------------------------
# 2. Generate gap-filling questions
# ---------------------------------------------------------------------------
def generate_questions(
    gaps: List[str], resume_text: str, jd_text: str
) -> QuestionsResponse:
    system = (
        "You are a professional career coach conducting a targeted interview "
        "to fill gaps between a candidate's resume and a job description. "
        "Respond ONLY with valid JSON."
    )

    MAX_QUESTIONS = 11
    gaps_formatted = "\n".join(f"[{i+1}] {g}" for i, g in enumerate(gaps))
    total_gaps = len(gaps)

    if total_gaps <= MAX_QUESTIONS:
        grouping_instruction = (
            f"There are {total_gaps} gaps. Generate one focused question per gap "
            f"(minimum 3, maximum {MAX_QUESTIONS})."
        )
    else:
        grouping_instruction = f"""There are {total_gaps} gaps but you MUST produce at most {MAX_QUESTIONS} questions.
Consolidate related gaps into single questions so EVERY gap is still addressed.
Grouping strategy (merge gaps in the same category):
  - Same tool/technology family (e.g. AWS + GCP + Azure → one cloud question)
  - Same skill category (e.g. all CI/CD gaps → one question)
  - All soft skills → one question
  - All certification / education gaps → one question
  - Similar job responsibilities → one question
Each merged question must naturally address ALL gaps it covers without mentioning gap numbers.
IMPORTANT: Every gap [1]–[{total_gaps}] must be covered by at least one question."""

    user = f"""
Generate interview questions to help fill the gaps between this candidate's resume and the job description.
The answers will be used to strengthen the resume, so questions must surface concrete achievements,
metrics, specific tools used, and responsibilities the candidate may have omitted.

IDENTIFIED GAPS (numbered):
{gaps_formatted}

RESUME CONTEXT:
{resume_text[:2000]}

JD CONTEXT:
{jd_text[:2000]}

{grouping_instruction}

Question writing rules:
- Be specific and actionable — no vague "tell me about yourself" style
- When covering multiple gaps, weave them into one coherent natural-sounding question
- Questions must be answerable in 2-5 sentences by the candidate
- Do NOT reference gap numbers in the question text itself

Return JSON:
{{
  "questions": [
    {{
      "question": "<the question text>",
      "gap_indices": [<list of 1-based gap numbers this question covers>]
    }}
  ]
}}
"""
    raw = _chat(system, user, model=MODEL_QUESTIONS, temperature=0.4)
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    data = json.loads(raw.strip())

    # Normalise: support both new object format and any plain-string fallback
    raw_questions = data.get("questions", [])
    question_strings: List[str] = []
    for q in raw_questions:
        if isinstance(q, dict):
            question_strings.append(q.get("question", ""))
        else:
            question_strings.append(str(q))

    # Hard-cap as a safety net
    question_strings = [q for q in question_strings if q][:MAX_QUESTIONS]

    return QuestionsResponse(questions=question_strings)


# ---------------------------------------------------------------------------
# 3. Generate suggestions from Q&A
# ---------------------------------------------------------------------------
def generate_suggestions(
    resume_text: str, jd_text: str, qa_pairs: List[QAPair]
) -> SuggestionsResponse:
    system = (
        "You are a senior resume writer, ATS specialist, and career strategist. "
        "You transform raw interview answers into precise, paste-ready resume improvements "
        "that maximise both ATS keyword scores and human recruiter impact. "
        "Every single suggestion must be grounded in what the candidate actually said. "
        "Respond ONLY with valid JSON."
    )

    # Number each Q&A so the model can cross-reference
    qa_formatted = "\n\n".join(
        f"[Q{i+1}] {qa.question}\n[A{i+1}] {qa.answer.strip() or '(No answer provided)'}"
        for i, qa in enumerate(qa_pairs)
    )

    # Filter to only pairs where the candidate gave a substantive answer
    answered_count = sum(
        1 for qa in qa_pairs
        if qa.answer and len(qa.answer.strip()) > 15
    )

    user = f"""
You are given a candidate's resume, a target job description, and their answers to gap-filling questions.

Your goal: generate the MAXIMUM number of specific, useful resume changes that will:
  (a) increase the ATS keyword score — by adding missing JD keywords naturally
  (b) increase the match score — by surfacing real skills/achievements the candidate revealed in their answers
  (c) make the resume more compelling to a human recruiter

=== RESUME ===
{resume_text}

=== JOB DESCRIPTION ===
{jd_text}

=== CANDIDATE Q&A ({answered_count} answered) ===
{qa_formatted}

---
PHASE 1 — EXTRACT what the candidate revealed:
Before generating suggestions, mentally list every useful fact, metric, tool, achievement,
or responsibility the candidate mentioned in their answers. This is your source of truth.

PHASE 2 — GENERATE SUGGESTIONS following these rules:

RULE 1 — GROUNDING (NON-NEGOTIABLE)
Every suggestion must trace back to something the candidate actually said.
Do NOT invent numbers, tools, or experiences not in the answers.
If the candidate gave no useful answer to a question, skip that gap.

RULE 2 — COVERAGE
Generate at least one suggestion for EVERY Q&A where the candidate gave a real answer (not blank / "N/A" / "I don't have that").
Aim to generate suggestions that collectively cover as many JD requirements as possible.

RULE 3 — PASTE-READY TEXT
Write suggestion text exactly as it should appear in the resume:
  - Experience bullets: strong action verb + what they did + tool/tech used + measurable outcome
    Example: "Architected a microservices migration from monolith to Kubernetes, reducing deployment time by 60%"
  - Skills section: exact text to add (e.g. "Docker, Kubernetes, Helm, ArgoCD")
  - Summary: complete rewritten sentence(s) incorporating JD keywords
  - Certifications: exact line to add
Do NOT write meta-instructions like "add a bullet about..." — write the actual text.

RULE 4 — JD KEYWORD INJECTION
Every suggestion should naturally embed at least one keyword or phrase from the JD.
This directly raises the ATS keyword score.

RULE 5 — QUANTIFY EVERYTHING
Whenever the candidate mentioned any number, percentage, time saving, team size, or scale — include it.
If they said "improved performance" and also said "by about 30%" — write "improved performance by ~30%".

RULE 6 — ONE CHANGE PER SUGGESTION
Split changes by section. A new bullet under Experience and an update to Skills = two separate suggestions.

RULE 7 — ORIGINAL TEXT
  - "original": copy the EXACT existing text from the resume that this suggestion replaces (verbatim)
  - "original": null when adding entirely new content

RULE 8 — IMPACT RATING (be honest)
  - "high"   = directly addresses a required/preferred skill explicitly listed in the JD
  - "medium" = adds useful context, secondary keywords, or soft-skill evidence
  - "low"    = formatting, clarity, or minor polish

RULE 9 — REASON
1-2 sentences: WHY this specific change improves this specific resume for THIS specific job.
Name the JD requirement it addresses.

Return ONLY this JSON (no markdown fences, no extra text):
{{
  "suggestions": [
    {{
      "id": "<uuid-style unique id>",
      "section": "<Summary | Skills | Experience | Projects | Education | Certifications>",
      "original": "<verbatim existing text to replace, or null>",
      "suggestion": "<exact paste-ready replacement or new text>",
      "reason": "<1-2 sentences tied to a specific JD requirement>",
      "impact": "<high | medium | low>"
    }}
  ]
}}
"""
    raw = _chat(system, user, model=MODEL_SUGGESTIONS, temperature=0.3)
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    data = json.loads(raw.strip())

    # Guarantee every suggestion has a unique id and a valid impact value
    valid_impacts = {"high", "medium", "low"}
    for s in data["suggestions"]:
        if not s.get("id"):
            s["id"] = str(uuid.uuid4())
        if s.get("impact") not in valid_impacts:
            s["impact"] = "medium"

    # Sort: high impact first, then medium, then low
    impact_order = {"high": 0, "medium": 1, "low": 2}
    data["suggestions"].sort(key=lambda s: impact_order.get(s.get("impact", "medium"), 1))

    return SuggestionsResponse(**data)


# ---------------------------------------------------------------------------
# 4. Generate updated scores after accepted suggestions
# ---------------------------------------------------------------------------
def calculate_updated_scores(
    resume_text: str, jd_text: str, accepted_suggestions: List[Suggestion]
) -> dict:
    system = (
        "You are a strict, senior ATS evaluator and resume coach. "
        "You re-score resumes after improvements are applied, using the same rubric "
        "you use for initial evaluations. Scores must be honest and consistent. "
        "Respond ONLY with valid JSON."
    )

    # Format accepted suggestions grouped by section with impact labels
    high   = [s for s in accepted_suggestions if getattr(s, 'impact', 'medium') == 'high']
    medium = [s for s in accepted_suggestions if getattr(s, 'impact', 'medium') == 'medium']
    low    = [s for s in accepted_suggestions if getattr(s, 'impact', 'medium') == 'low']

    def fmt(lst):
        return "\n".join(f"  [{s.section}] {s.suggestion}" for s in lst) or "  (none)"

    accepted_block = (
        f"HIGH IMPACT CHANGES:\n{fmt(high)}\n\n"
        f"MEDIUM IMPACT CHANGES:\n{fmt(medium)}\n\n"
        f"LOW IMPACT CHANGES:\n{fmt(low)}"
    )

    user = f"""
The candidate has accepted the following resume improvements.
Your task: re-score the resume AS IF these improvements have already been applied.

=== ORIGINAL RESUME ===
{resume_text}

=== JOB DESCRIPTION ===
{jd_text}

=== ACCEPTED IMPROVEMENTS ===
{accepted_block}

---
STEP 1 — MENTALLY APPLY CHANGES:
Read every accepted improvement above. Imagine the resume with all these changes incorporated.
This "improved resume" is what you are scoring — not the original.

STEP 2 — RE-SCORE ATS (score the IMPROVED resume):
  A) Section headings clearly labelled? [0-15]
  B) No tables/columns/graphics that break ATS parsers? [0-10]
  C) Consistent date formatting and bullet structure? [0-10]
  D) Quantified achievements with metrics? [0-20]
  E) Relevant JD keywords now present in improved resume? [0-25]
  F) No spelling/grammar errors? [0-10]
  G) Contact info present? [0-10]
  updated_ats_score = sum of A-G

STEP 3 — RE-SCORE MATCH (score the IMPROVED resume vs JD):
  A) Required hard skills coverage after improvements? [0-30]
  B) Required soft skills / domain knowledge coverage? [0-15]
  C) Years-of-experience alignment? [0-20]
  D) Seniority level alignment? [0-15]
  E) Industry / domain knowledge match? [0-10]
  F) Certifications or education requirements met? [0-10]
  updated_match_score = sum of A-F

STEP 4 — SANITY CHECK:
- updated_ats_score must be >= the original (improvements can't hurt ATS formatting)
- updated_match_score must be >= the original (accepted improvements add missing keywords/skills)
- High-impact changes accepted: expect a meaningful score increase (5-20 points per high change)
- Low-impact only: expect a small increase (1-5 points total)
- Do NOT give the same score as the original unless literally nothing changed
- Do NOT inflate beyond what the evidence supports

Return ONLY this JSON (no markdown, no extra text):
{{
  "updated_ats_score": <integer 0-100>,
  "updated_match_score": <integer 0-100>
}}
"""
    raw = _chat(system, user, model=MODEL_SCORES, temperature=0.1)
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    result = json.loads(raw.strip())

    # Python-level clamp: scores must stay in [0, 100]
    result["updated_ats_score"]   = max(0, min(100, int(result["updated_ats_score"])))
    result["updated_match_score"] = max(0, min(100, int(result["updated_match_score"])))

    return result


# ---------------------------------------------------------------------------
# 5. Generate LaTeX resume
# ---------------------------------------------------------------------------
from app.services.templates import get_template

def generate_latex_resume(
    resume_text: str,
    accepted_suggestions: List[Suggestion],
    template_id: str,
    target_pages: int = None,
) -> str:
    accepted_text = "\n".join(
        f"[{s.section}] {s.suggestion}" for s in accepted_suggestions
    )

    tmpl = get_template(template_id)
    preamble     = tmpl["preamble"]
    instructions = tmpl["instructions"]
    pages        = tmpl["pages"]

    if target_pages == 1:
        page_note = "Keep the resume to EXACTLY 1 page. Condense bullets if needed."
    elif target_pages == 2:
        page_note = "Expand to fill 2 pages. Add detail to experience and projects."
    else:
        page_note = {
            "1":   "Keep the resume to EXACTLY 1 page. Condense bullets if needed.",
            "2":   "Expand to fill 2 pages. Add detail to experience and projects.",
            "1-2": "Use as many pages as the content requires (1 or 2).",
        }.get(pages, "")

    system = (
        "You are an expert LaTeX resume writer. "
        "You write ONLY the \\begin{document}...\\end{document} body — "
        "the preamble is already fixed and will be prepended automatically. "
        "Respond ONLY with raw LaTeX starting with \\begin{document} — "
        "no markdown fences, no \\documentclass, no \\usepackage, no explanation."
    )

    user = f"""The following LaTeX preamble is ALREADY included — do NOT repeat or modify it.
The commands and environments it defines are available for you to use:

--- PREAMBLE (for reference only, do NOT output this) ---
{preamble}
--- END PREAMBLE ---

TEMPLATE INSTRUCTIONS (how to use the preamble's commands):
{instructions}

PAGE REQUIREMENT: {page_note}

RESUME DATA:
{resume_text}

ACCEPTED IMPROVEMENTS TO INCORPORATE:
{accepted_text if accepted_text else "None."}

OUTPUT RULES:
- Start your output with \\begin{{document}} — nothing before it
- End your output with \\end{{document}} — nothing after it
- Do NOT output \\documentclass, \\usepackage, or any preamble commands
- Escape ALL special LaTeX characters in user content: & → \\&, % → \\%, $ → \\$, # → \\#, _ → \\_
- URLs and emails inside \\href{{}}{{}} do NOT need escaping
- Use ONLY the commands defined in the preamble above
"""
    body = _chat(system, user, model=MODEL_LATEX, temperature=0.2)

    # Strip any accidental markdown fences
    if body.startswith("```"):
        body = body.split("```")[1]
        if body.startswith("latex") or body.startswith("tex"):
            body = body.split("\n", 1)[1] if "\n" in body else body[4:]
        body = body.strip()

    # Strip any accidental preamble lines GPT may have emitted despite instructions
    # (remove everything before the first \begin{document})
    if "\\begin{document}" in body:
        body = body[body.index("\\begin{document}"):]

    # Inject the preamble in Python — guaranteed correct every time
    full_latex = preamble.strip() + "\n" + body.strip()

    # Embed the RezJd watermark as an invisible 1pt white text node
    # just before \end{document} so pdfplumber can detect it on re-upload.
    # Requires a color package (\color) — skip it if the preamble has none,
    # otherwise the watermark itself would break the compile.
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
# 6. GPT LaTeX Repair Agent
# ---------------------------------------------------------------------------
async def repair_latex(error_log: str, broken_source: str) -> str:
    """
    Given a compile error log and the broken LaTeX source, return fixed LaTeX.
    Called by the compile pipeline on each failed attempt.
    """
    system = (
        "You are an expert LaTeX debugger. "
        "You receive a compile error log and broken LaTeX source. "
        "You return ONLY the fully corrected LaTeX source — no explanations, "
        "no markdown fences, no comments about what you changed."
    )
    user = f"""The following LaTeX source failed to compile.

COMPILE ERROR:
{error_log}

BROKEN LATEX SOURCE:
{broken_source}

Fix ALL errors. Return only the corrected, complete LaTeX source.
Common fixes to apply:
- Escape unescaped special characters: & % $ # _ {{ }} ~ ^ outside math/commands
- Close any unclosed \\begin{{env}} with matching \\end{{env}}
- Fix unmatched braces
- Replace any invalid or undefined commands with valid equivalents
- Ensure \\begin{{document}} and \\end{{document}} are present
- Do NOT remove any resume content — only fix LaTeX syntax
"""
    # Use asyncio.to_thread since _chat is synchronous
    import asyncio
    result = await asyncio.to_thread(
        _chat, system, user, MODEL_LATEX_REPAIR, 0.1
    )
    # Strip any accidental markdown fences
    if result.startswith("```"):
        parts = result.split("```")
        result = parts[1]
        if result.startswith("latex") or result.startswith("tex"):
            result = result.split("\n", 1)[1] if "\n" in result else result[5:]
    return result.strip()
