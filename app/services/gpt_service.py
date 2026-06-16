"""
All GPT interactions are centralised here.
"""
import json
import uuid
from typing import List

from openai import OpenAI

from app.config import (
    OPENAI_API_KEY,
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

client = OpenAI(api_key=OPENAI_API_KEY)


def _chat(system: str, user: str, model: str, temperature: float = 0.3) -> str:
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# 1. Analyse resume vs JD
# ---------------------------------------------------------------------------
def analyze_resume_jd(
    resume_text: str,
    jd_text: str,
    is_rezjd_generated: bool = False,
) -> AnalyzeResponse:
    system = (
        "You are a strict, honest ATS (Applicant Tracking System) evaluator and resume coach. "
        "You score resumes realistically — never inflate scores to make users feel good. "
        "Respond ONLY with valid JSON matching the schema provided."
    )

    if is_rezjd_generated:
        scoring_context = """
IMPORTANT — REZJD-OPTIMISED RESUME:
This resume was already professionally tailored and ATS-optimised by the RezJd platform.
Score it accordingly: it should receive genuinely high scores (typically 75-95) if it is
well-structured, keyword-rich, and closely matches the JD. Do NOT discount scores artificially.
Still identify any remaining gaps or areas that could be improved further.
"""
    else:
        scoring_context = """
IMPORTANT — HONEST SCORING RULES:
Score this resume strictly and honestly, as a real ATS system would.
- Most unoptimised resumes score between 20-55 on ats_score.
- Most candidates score between 25-60 on match_score against a specific JD.
- Only give high scores (70+) if the resume genuinely has strong keyword coverage,
  proper formatting, measurable achievements, and closely matches the JD.
- Do NOT inflate scores. Users rely on accurate scores to understand where they really stand.
"""

    user = f"""
Compare the following resume and job description.

RESUME:
{resume_text}

JOB DESCRIPTION:
{jd_text}

{scoring_context}

Return JSON with this exact schema:
{{
  "ats_score": <integer 0-100>,
  "match_score": <integer 0-100>,
  "gaps": [<list of 3-10 specific skill/experience gaps as strings>],
  "resume_summary": "<2-3 sentence summary of the resume>",
  "jd_summary": "<2-3 sentence summary of the job requirements>"
}}

Scoring definitions:
- ats_score: how well the resume is formatted and keyword-optimised for ATS parsing
  (considers: clear section headings, relevant keywords, no tables/columns that break parsers,
  measurable achievements, no typos)
- match_score: how well the candidate's actual skills and experience match the JD requirements
  (considers: required skills coverage, years of experience, seniority level alignment,
  domain knowledge match)
- gaps: concrete missing skills, experiences, certifications, or keywords found in JD but absent
  or weak in the resume (be specific, e.g. "No mention of CI/CD pipelines" not "missing DevOps")
"""
    raw = _chat(system, user, model=MODEL_ANALYZE)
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
    gaps_formatted = "\n".join(f"- {g}" for g in gaps)
    user = f"""
Based on these identified gaps between the resume and job description, generate
between 3 and 10 targeted questions to gather information needed to strengthen
the resume. Questions should be specific, actionable, and help surface
achievements, metrics, or skills the candidate may have omitted.

IDENTIFIED GAPS:
{gaps_formatted}

RESUME CONTEXT:
{resume_text[:1500]}

JD CONTEXT:
{jd_text[:1500]}

Return JSON:
{{
  "questions": ["<question 1>", "<question 2>", ...]
}}

Generate exactly as many questions as needed (3 minimum, 10 maximum).
"""
    raw = _chat(system, user, model=MODEL_QUESTIONS, temperature=0.5)
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    data = json.loads(raw.strip())
    return QuestionsResponse(**data)


# ---------------------------------------------------------------------------
# 3. Generate suggestions from Q&A
# ---------------------------------------------------------------------------
def generate_suggestions(
    resume_text: str, jd_text: str, qa_pairs: List[QAPair]
) -> SuggestionsResponse:
    system = (
        "You are an expert resume writer. Based on answers provided by the "
        "candidate, generate specific, actionable resume improvement suggestions. "
        "Respond ONLY with valid JSON."
    )
    qa_formatted = "\n".join(
        f"Q: {qa.question}\nA: {qa.answer}" for qa in qa_pairs
    )
    user = f"""
Using the candidate's answers below, generate targeted resume improvement suggestions.

RESUME:
{resume_text}

JOB DESCRIPTION:
{jd_text[:1500]}

CANDIDATE Q&A:
{qa_formatted}

Return JSON:
{{
  "suggestions": [
    {{
      "id": "<unique id>",
      "section": "<resume section e.g. Summary, Skills, Experience, Projects>",
      "original": "<existing text to replace, or null if adding new content>",
      "suggestion": "<exact new text to add or replace>",
      "reason": "<1-2 sentence explanation of why this improves the resume>"
    }}
  ]
}}

Rules:
- Each suggestion must directly improve job match score
- Include quantified achievements where the candidate provided metrics
- Use keywords from the JD naturally
- Be specific and concrete — no vague advice
"""
    raw = _chat(system, user, model=MODEL_SUGGESTIONS, temperature=0.4)
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    data = json.loads(raw.strip())
    # Ensure all suggestions have a unique id
    for s in data["suggestions"]:
        if not s.get("id"):
            s["id"] = str(uuid.uuid4())
    return SuggestionsResponse(**data)


# ---------------------------------------------------------------------------
# 4. Generate updated scores after accepted suggestions
# ---------------------------------------------------------------------------
def calculate_updated_scores(
    resume_text: str, jd_text: str, accepted_suggestions: List[Suggestion]
) -> dict:
    system = (
        "You are an expert ATS and resume evaluator. "
        "Respond ONLY with valid JSON."
    )
    accepted_text = "\n".join(
        f"[{s.section}] {s.suggestion}" for s in accepted_suggestions
    )
    user = f"""
The candidate has accepted the following resume improvements:

ACCEPTED IMPROVEMENTS:
{accepted_text}

ORIGINAL RESUME:
{resume_text}

JOB DESCRIPTION:
{jd_text}

Estimate the NEW ats_score and match_score after applying these improvements.

Return JSON:
{{
  "updated_ats_score": <integer 0-100>,
  "updated_match_score": <integer 0-100>
}}
"""
    raw = _chat(system, user, model=MODEL_SCORES)
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


# ---------------------------------------------------------------------------
# 5. Generate LaTeX resume
# ---------------------------------------------------------------------------
from app.services.templates import get_template

def generate_latex_resume(
    resume_text: str,
    accepted_suggestions: List[Suggestion],
    template_id: str,
    preferred_pages: str = "auto",
) -> str:
    accepted_text = "\n".join(
        f"[{s.section}] {s.suggestion}" for s in accepted_suggestions
    )

    tmpl = get_template(template_id)
    preamble     = tmpl["preamble"]
    instructions = tmpl["instructions"]
    pages        = tmpl["pages"]

    # User preference overrides template default (unless "auto")
    effective_pages = preferred_pages if preferred_pages in ("1", "2") else pages

    page_note = {
        "1":   "Keep the resume to EXACTLY 1 page. Condense bullets if needed. However, if the content is too large to fit on 1 page, it is acceptable for the content to overflow to a second page rather than omitting important information.",
        "2":   "Expand to fill 2 pages. Add detail to experience and projects. If the content is insufficient for 2 pages, use 1 page instead.",
        "1-2": "Use as many pages as the content naturally requires (1 or 2). Do not artificially condense or pad.",
    }.get(effective_pages, "")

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
    # just before \end{document} so pdfplumber can detect it on re-upload
    from app.services.extractor import REZJD_WATERMARK
    watermark_tex = (
        "\n% RezJd watermark\n"
        "\\begingroup\\color{white}\\fontsize{1pt}{1pt}\\selectfont"
        f"\\mbox{{{REZJD_WATERMARK}}}"
        "\\endgroup\n"
    )
    if "\\end{document}" in full_latex:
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
