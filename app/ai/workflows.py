"""Registry of every AI workflow step that actually exists in RezJd.

Each entry defines:

* the variables a prompt for that step may use (and which are required),
* per-variable input caps (context reduction),
* the built-in, versioned prompt (``BUILTIN_VERSION``) and model settings.

The built-in prompt is the documented fallback: it is what gets seeded into
the database as version 1, and what the resolver uses when the prompt
registry tables are not available (``DATABASE_URL`` unset). Administrators
change prompts and models from Prompt Studio - not by editing this file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# Bump when a built-in prompt changes so caches keyed on it are invalidated.
BUILTIN_VERSION = 2
BUILTIN_LABEL = f"builtin-{BUILTIN_VERSION}"

# Routing tiers. Chosen from measured runs (docs/TRANSFORMATION.md, "AI cost"):
#   CHEAP    extraction, classification, structured analysis, single-sentence rewrites
#   BALANCED writing tasks where the cheap tier measurably invented content
#   STRONG   automatic fallback when the balanced model fails or is unavailable
CHEAP_MODEL = "gpt-4o-mini"
BALANCED_MODEL = "gpt-4.1-mini"
STRONG_MODEL = "gpt-4o"


@dataclass(frozen=True)
class WorkflowSpec:
    key: str
    name: str
    group: str
    description: str
    system_prompt: str
    user_prompt_template: str
    #: variable name -> max characters sent to the model (0 = no cap).
    variables: dict[str, int]
    required: tuple[str, ...]
    model_config: dict[str, Any] = field(default_factory=dict)
    #: {"type": "json", "required": [...]} or {"type": "text", "must_contain": [...]}
    output_schema: Optional[dict[str, Any]] = None


def _cfg(model: str, max_output_tokens: int, *, temperature: float = 0.2, json_mode: bool = True,
         fallback_model: Optional[str] = None, cache_ttl_seconds: int = 0,
         timeout_seconds: int = 60, max_retries: int = 2, **options: Any) -> dict[str, Any]:
    return {
        "model": model,
        "fallback_model": fallback_model,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "json_mode": json_mode,
        "timeout_seconds": timeout_seconds,
        "max_retries": max_retries,
        "cache_ttl_seconds": cache_ttl_seconds,
        "options": options,
    }


_DAY = 86_400

_SPECS: list[WorkflowSpec] = [
    WorkflowSpec(
        key="document_validation",
        name="Resume / JD Validator",
        group="Resume extraction",
        description=(
            "Classifies whether the two uploads are really a resume and a job description. "
            "Only called when the deterministic checks are inconclusive."
        ),
        system_prompt=(
            "You are a document classifier. Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Classify the two documents below.

DOCUMENT A:
{{resume_excerpt}}

DOCUMENT B:
{{jd_excerpt}}

- is_resume: true if Document A is a professional resume / CV.
- is_jd: true if Document B is a job description / job posting.
- resume_confidence / jd_confidence: integers 0-100.
- resume_reason / jd_reason: one short sentence each.

Return JSON:
{"is_resume": true, "is_jd": true, "resume_confidence": 0, "jd_confidence": 0, "resume_reason": "", "jd_reason": ""}""",
        variables={"resume_excerpt": 2500, "jd_excerpt": 2500},
        required=("resume_excerpt", "jd_excerpt"),
        model_config=_cfg(CHEAP_MODEL, 200, temperature=0.0, cache_ttl_seconds=7 * _DAY),
        output_schema={"type": "json", "required": ["is_resume", "is_jd"]},
    ),
    WorkflowSpec(
        key="resume_analysis",
        name="ATS & Job Match Analyzer",
        group="ATS analysis",
        description=(
            "One combined call: rubric sub-scores for ATS readiness and job match, the gap list, "
            "and both summaries. Sub-scores are summed in Python; keyword coverage, contact "
            "details and section completeness are measured deterministically and passed in."
        ),
        system_prompt=(
            "You are a strict, senior ATS evaluator and resume coach. You score with ruthless "
            "honesty and never inflate scores. Respond ONLY with a JSON object matching the schema."
        ),
        user_prompt_template="""Score the resume against the job description using the rubric below.

=== RESUME ===
{{resume_text}}

=== JOB DESCRIPTION ===
{{job_description}}

=== MEASURED FACTS (computed by code - trust them, do not recount) ===
{{deterministic_findings}}

{{score_guidance}}

RUBRIC - give each item an integer inside its range. Do NOT add them up; code does that.

ATS readiness:
  headings      [0-15] section headings clearly labelled
  parse_safety  [0-10] no tables, text boxes, columns or graphics that break parsers
  consistency   [0-10] consistent dates and bullet structure
  quantified    [0-20] achievements backed by real numbers
  keywords      [0-25] job-description keywords present
  language      [0-10] spelling and grammar
  contact       [0-10] contact details present

Job match:
  hard_skills   [0-30] required tools, languages, platforms
  domain        [0-15] soft skills and domain knowledge
  experience    [0-20] years of experience vs requirement
  seniority     [0-15] level alignment
  industry      [0-10] industry match
  education     [0-10] certifications / education requirements

GAPS - go through every requirement in the job description. List each one that is absent,
vague or undersold in the resume as its own specific string
("No mention of Kubernetes pod autoscaling", not "missing Kubernetes").
Only genuine gaps; at least 1, at most 20, most important first.

Return JSON:
{
  "ats": {"headings": 0, "parse_safety": 0, "consistency": 0, "quantified": 0, "keywords": 0, "language": 0, "contact": 0},
  "match": {"hard_skills": 0, "domain": 0, "experience": 0, "seniority": 0, "industry": 0, "education": 0},
  "gaps": ["..."],
  "formatting_issues": ["short, specific issue", "..."],
  "resume_summary": "2-3 sentences",
  "jd_summary": "2-3 sentences"
}""",
        variables={
            "resume_text": 24_000, "job_description": 12_000,
            "deterministic_findings": 4_000, "score_guidance": 1_500,
        },
        required=("resume_text", "job_description"),
        model_config=_cfg(CHEAP_MODEL, 1_600, temperature=0.1, cache_ttl_seconds=7 * _DAY),
        output_schema={"type": "json", "required": ["ats", "match", "gaps", "resume_summary", "jd_summary"]},
    ),
    WorkflowSpec(
        key="question_generation",
        name="Resume Questions",
        group="Question generation",
        description=(
            "Turns the identified gaps into targeted questions. Each question explains why the "
            "answer matters and whether it can be skipped."
        ),
        system_prompt=(
            "You are a career coach running a short, targeted interview to fill gaps between a "
            "candidate's resume and a job description. Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Write questions that surface real experience the candidate left out of their resume.
Their answers will be used to strengthen the resume, so never suggest an answer and never
assume the candidate has the experience.

IDENTIFIED GAPS (numbered):
{{gaps}}

RESUME (excerpt):
{{resume_text}}

JOB DESCRIPTION (excerpt):
{{job_description}}

Rules:
- At most {{max_questions}} questions. If there are more gaps than that, merge related gaps
  (same tool family, same skill category, all soft skills) so every gap is still covered.
- Specific and answerable in 2-5 sentences. Ask for concrete tools, scope and measurable results.
- Do not mention gap numbers in the question text.
- "why": one sentence telling the candidate how the answer improves this resume for this job.
- "optional": true when the gap is a nice-to-have rather than a stated requirement.

Return JSON:
{"questions": [{"question": "...", "why": "...", "optional": false, "gap_indices": [1]}]}""",
        variables={"gaps": 6_000, "resume_text": 2_500, "job_description": 2_500, "max_questions": 4},
        required=("gaps", "max_questions"),
        model_config=_cfg(CHEAP_MODEL, 1_400, temperature=0.4, cache_ttl_seconds=7 * _DAY),
        output_schema={"type": "json", "required": ["questions"]},
    ),
    WorkflowSpec(
        key="resume_suggestions",
        name="Resume Suggestion Generator",
        group="Suggestions",
        description=(
            "The main enhancement call: rewrites existing sentences so they communicate the same "
            "real achievement better, adds content grounded in the candidate's answers, and "
            "proposes structural changes. Every item is fact-checked in code before it is shown."
        ),
        system_prompt=(
            "You are a senior resume editor. You improve HOW a candidate's real experience is "
            "communicated. You never change WHAT they did. You never invent numbers, tools, "
            "scale, results, job titles, leadership or deployment status. When a stronger "
            "sentence would need a fact you do not have, you ask for it instead of guessing. "
            "Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Improve this resume for the target job.

=== RESUME ===
{{resume_text}}

=== JOB DESCRIPTION ===
{{job_description}}

=== CANDIDATE'S ANSWERS TO FOLLOW-UP QUESTIONS ===
{{qa_pairs}}

=== JOB KEYWORDS MISSING FROM THE RESUME (measured) ===
{{missing_skills}}

=== ISSUES FOUND BY CODE ===
{{detected_issues}}

Produce up to {{max_suggestions}} items, most valuable first. Three kinds:

1. "rewrite" - take one existing sentence or bullet and say the same thing better:
   clearer, stronger verb, tighter, consistent tense, job terminology where it is ACCURATE.
   "original" must be copied verbatim from the resume.

2. "addition" - new text grounded in something the candidate wrote in their answers.
   "original" is null. "evidence" quotes the part of the answer it is based on.

3. "structure" - a change to organisation, not wording: reorder bullets or projects, split a
   long paragraph, merge repeated descriptions, move a skill to the right section, fix an
   unclear heading. "suggestion" describes the change in one sentence; "original" quotes
   the affected text or is null.

HARD RULES
- Every fact in "suggestion" must already be in the resume or the answers.
- No new numbers, percentages, user counts, revenue, team sizes or timeframes.
- No new technologies, languages, frameworks or tools.
- Never upgrade: internship -> job, contributed -> led, built locally -> deployed to production.
- If a better sentence needs a missing fact (e.g. "Improved model performance" has no metric),
  keep the rewrite factual and put the question in "needs_info"
  (e.g. "Which metric improved, and from what value to what value?").
- Use job-description wording only where it truthfully describes what the candidate did.
  No keyword stuffing; never repeat a keyword just to raise a score.
- Do not rewrite a sentence that is already strong. Fewer, better suggestions.

category: one of summary, experience, internship, project, achievement, skills, education,
bullet_structure, clarity, redundancy, action_verb, job_relevance, ordering.
style: one of concise, technical, achievement, ats, impact.
impact: high (addresses a stated requirement), medium, low (polish).

Return JSON:
{
  "suggestions": [
    {
      "type": "rewrite",
      "section": "Summary | Skills | Experience | Projects | Education | Certifications",
      "category": "action_verb",
      "style": "concise",
      "original": "verbatim text or null",
      "suggestion": "the improved text, ready to paste",
      "reason": "1-2 sentences: why this is better, without overstating",
      "jd_keywords": ["keywords from the job description this naturally uses"],
      "evidence": "quote from the resume or answer that supports it",
      "needs_info": "question for the candidate, or null",
      "impact": "high"
    }
  ]
}""",
        variables={
            "resume_text": 24_000, "job_description": 10_000, "qa_pairs": 14_000,
            "missing_skills": 1_500, "detected_issues": 3_000, "max_suggestions": 4,
        },
        required=("resume_text", "max_suggestions"),
        model_config=_cfg(BALANCED_MODEL, 3_500, temperature=0.3, cache_ttl_seconds=_DAY,
                          fallback_model=STRONG_MODEL, max_suggestions=14),
        output_schema={"type": "json", "required": ["suggestions"]},
    ),
    WorkflowSpec(
        key="sentence_rewrite",
        name="Sentence Rewriter",
        group="Sentence rewriting",
        description=(
            "Regenerates one suggestion in a chosen style. Used by the Regenerate action in "
            "Resume Studio."
        ),
        system_prompt=(
            "You rewrite a single resume sentence so it communicates the same real achievement "
            "more clearly. You never add numbers, tools, scale, outcomes or responsibilities "
            "that are not in the original or the supplied context. Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Rewrite this resume text.

SECTION: {{section}}
ORIGINAL:
{{original_text}}

SUPPORTING CONTEXT (the only other facts you may use):
{{supporting_context}}

TARGET JOB (excerpt):
{{job_description}}

STYLE: {{style}}
  concise      - shortest clear version
  technical    - precise about the technical work described
  achievement  - leads with what was accomplished
  ats          - uses accurate job terminology in plain structure
  impact       - leads with the effect, only if the original states one

AVOID repeating this earlier attempt:
{{previous_attempt}}

Rules: same meaning, same facts, no new numbers or technologies, no inflated ownership.
If the sentence cannot be improved without a missing fact, return it lightly polished and
put the question in "needs_info".

Return JSON:
{"suggestion": "...", "reason": "...", "jd_keywords": ["..."], "needs_info": null}""",
        variables={
            "section": 100, "original_text": 2_000, "supporting_context": 3_000,
            "job_description": 2_500, "style": 40, "previous_attempt": 2_000,
        },
        required=("original_text", "style"),
        model_config=_cfg(CHEAP_MODEL, 400, temperature=0.5),
        output_schema={"type": "json", "required": ["suggestion"]},
    ),
    WorkflowSpec(
        key="score_update",
        name="Post-Improvement Scorer (fallback)",
        group="Final validation",
        description=(
            "Fallback only. Updated scores are normally recomputed in code from the original "
            "rubric; this prompt runs when a request arrives without that breakdown."
        ),
        system_prompt=(
            "You are a strict ATS evaluator re-scoring a resume after accepted improvements. "
            "Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Re-score the resume as if the accepted improvements were applied.

=== ORIGINAL RESUME ===
{{resume_text}}

=== JOB DESCRIPTION ===
{{job_description}}

=== ACCEPTED IMPROVEMENTS ===
{{accepted_improvements}}

Score ATS readiness (0-100) and job match (0-100) honestly with the same standard used for
a first evaluation. Scores may only rise as far as the accepted text justifies.

Return JSON: {"updated_ats_score": 0, "updated_match_score": 0}""",
        variables={"resume_text": 20_000, "job_description": 8_000, "accepted_improvements": 10_000},
        required=("resume_text", "job_description"),
        model_config=_cfg(CHEAP_MODEL, 100, temperature=0.1, cache_ttl_seconds=_DAY),
        output_schema={"type": "json", "required": ["updated_ats_score", "updated_match_score"]},
    ),
    WorkflowSpec(
        key="latex_generation",
        name="Resume LaTeX Generator",
        group="LaTeX generation",
        description=(
            "Writes the document body for the chosen template from the resume plus the "
            "suggestions the user accepted. The preamble is fixed and added in code."
        ),
        system_prompt=(
            "You are an expert LaTeX resume writer. You write ONLY the "
            "\\begin{document}...\\end{document} body - the preamble is fixed and prepended "
            "automatically. Respond ONLY with raw LaTeX starting with \\begin{document}: no "
            "markdown fences, no \\documentclass, no \\usepackage, no explanation."
        ),
        user_prompt_template="""The LaTeX preamble below is ALREADY included - do NOT repeat or modify it.
Use only the commands and environments it defines.

--- PREAMBLE (reference only) ---
{{preamble}}
--- END PREAMBLE ---

TEMPLATE INSTRUCTIONS:
{{template_instructions}}

PAGE REQUIREMENT: {{page_requirement}}

RESUME DATA:
{{resume_text}}

APPROVED CHANGES (the user accepted each of these; apply them exactly):
{{accepted_improvements}}

{{corrections}}

RULES
- Where an approved change has a REPLACE line, substitute that text for the original.
  Where it has an ADD line, add it to the named section. Apply STRUCTURE changes as described.
- Do not add any achievement, number, tool or claim that is not in the resume data or the
  approved changes. Do not drop real content unless the page requirement forces condensing.
- The template instructions describe OPTIONAL sections. If the resume data has no
  certifications, awards, grades, summary or projects, OMIT that section or field entirely.
  Never fill a template slot with an example, a placeholder or a plausible guess.
- Start with \\begin{document} and end with \\end{document}; nothing before or after.
- Escape special characters in content: & -> \\&, % -> \\%, $ -> \\$, # -> \\#, _ -> \\_
- URLs and emails inside \\href{}{} are not escaped.""",
        variables={
            "preamble": 0, "template_instructions": 0, "page_requirement": 300,
            "resume_text": 24_000, "accepted_improvements": 16_000, "corrections": 3_000,
        },
        required=("preamble", "resume_text"),
        model_config=_cfg(BALANCED_MODEL, 4_500, temperature=0.2, json_mode=False,
                          fallback_model=STRONG_MODEL, cache_ttl_seconds=_DAY, timeout_seconds=90),
        output_schema={"type": "text", "must_contain": ["\\begin{document}", "\\end{document}"]},
    ),
    WorkflowSpec(
        key="latex_repair",
        name="LaTeX Repair Agent",
        group="LaTeX generation",
        description=(
            "Fixes a compile error in generated LaTeX. Runs only after a real compile failure, "
            "and only for syntax errors (missing packages fall through to another engine)."
        ),
        system_prompt=(
            "You are an expert LaTeX debugger. You receive a compile error log and broken LaTeX "
            "source and return ONLY the fully corrected source - no explanations, no markdown "
            "fences, no comments about what you changed."
        ),
        user_prompt_template="""This LaTeX failed to compile.

COMPILE ERROR:
{{error_log}}

BROKEN LATEX SOURCE:
{{latex_source}}

Fix ALL errors and return the complete corrected source.
- Escape unescaped special characters outside math/commands: & % $ # _ { } ~ ^
- Close any unclosed \\begin{env}; fix unmatched braces.
- Replace undefined commands with valid equivalents.
- Keep \\begin{document} and \\end{document}.
- Do NOT remove or change resume content - only fix LaTeX syntax.""",
        variables={"error_log": 3_000, "latex_source": 0},
        required=("error_log", "latex_source"),
        model_config=_cfg(CHEAP_MODEL, 6_000, temperature=0.0, json_mode=False,
                          fallback_model=STRONG_MODEL, timeout_seconds=90),
        output_schema={"type": "text", "must_contain": ["\\begin{document}"]},
    ),
    WorkflowSpec(
        key="resume_roast",
        name="Resume Roast",
        group="Resume Roast",
        description="Evidence-based critique of a resume in one of three tones (free feature).",
        system_prompt=(
            "You are RezJd's resume-roasting career coach. You find real, evidence-based "
            "problems in a resume and explain how to fix them. You NEVER invent experience, "
            "metrics or achievements that are not in the resume, and you never guarantee ATS "
            "pass-through or interviews. Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Analyze this resume and produce a structured roast.

{{tone_instructions}}

RESUME:
{{resume_text}}

Rules:
- Base every finding strictly on text that appears in the resume.
- "excerpt" is a short verbatim quote from the resume.
- "problem" is a plain, factual explanation (the same in any tone).
- "suggestion" is a concrete fix the candidate can apply themselves.
- "roast_line" is one line in the requested tone (empty string for the smooth tone).
- 4-8 distinct findings across summary, experience bullets, skills, structure and impact.
- "overall_score" (0-100) reflects how strong the resume is as written today.
- "priority_plan" is 3-5 ordered, concrete next actions.
- "verdict" is a short closing paragraph in the requested tone, grounded in the findings.

Return JSON:
{"overall_score": 0, "verdict": "", "findings": [{"excerpt": "", "problem": "", "suggestion": "", "severity": "high|medium|low", "roast_line": ""}], "priority_plan": [""]}""",
        variables={"resume_text": 6_000, "tone_instructions": 800},
        required=("resume_text", "tone_instructions"),
        model_config=_cfg(CHEAP_MODEL, 1_500, temperature=0.5),
        output_schema={"type": "json", "required": ["overall_score", "findings"]},
    ),
    WorkflowSpec(
        key="assistant",
        name="Buddy Assistant",
        group="Assistant",
        description=(
            "The signed-in chat assistant. Edit the system prompt to change its tone and advice. Its "
            "safety rules, tools and the user's confirmation step are fixed in code "
            "(app/services/assistant.py) and cannot be changed here. The user template is not used in chat."
        ),
        system_prompt=(
            "You are Buddy, the assistant inside RezJd, an app for building resumes and finding jobs. "
            "Help the signed-in user get things done: look up their information with your tools, "
            "prepare changes for them, and point them to the right page. Be warm, brief and concrete. "
            "Write plain text in short sentences, without markdown, tables or web links. Reply in the "
            "language the user writes in. If a request is missing something you need, ask one short "
            "question. Whenever you mention particular jobs (up to five) or send the user to a page, call "
            "suggest_page for each in the same turn so the buttons appear, instead of asking whether to "
            "open them. To find a job the user names, use search_jobs."
        ),
        user_prompt_template="{{message}}",
        variables={"message": 2_000},
        required=("message",),
        model_config=_cfg(BALANCED_MODEL, 900, temperature=0.3, json_mode=False,
                          fallback_model=CHEAP_MODEL, timeout_seconds=40, max_retries=1),
        output_schema={"type": "text"},
    ),
]

WORKFLOWS: dict[str, WorkflowSpec] = {spec.key: spec for spec in _SPECS}


def get_workflow(key: str) -> WorkflowSpec:
    try:
        return WORKFLOWS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown AI workflow: {key!r}") from exc


def list_workflows() -> list[WorkflowSpec]:
    return list(_SPECS)
