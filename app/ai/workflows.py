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

from app.ai.style import STYLE_RULES

# Bump when a built-in prompt changes so caches keyed on it are invalidated.
BUILTIN_VERSION = 3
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

GAPS - go through every requirement in the job description and search the WHOLE resume for it,
projects and skills included, before calling it a gap.
- Absent: "No mention of Kafka or any message broker".
- Present but thin: say what is there and what is missing, naming the project:
  "AI Memory Chatbot uses RAG, but chunking and reranking are not described".
- Never write "No mention of X" when X, or an obvious form of it, is in the resume.
- Skip company marketing, perks and generic soft skills.
At least 1, at most 12, most important first.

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
            "You are a hiring engineer who has read the candidate's resume closely. You ask short, "
            "specific questions about their real projects to find experience they left out. "
            "Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Write questions that find real experience missing from this resume.
The answers become resume bullets, so each question must be answerable with a fact.

RESUME:
{{resume_text}}

JOB DESCRIPTION:
{{job_description}}

GAPS FOUND (numbered, most important first):
{{gaps}}

HOW TO ASK
- First find the place: which project or job in the resume is closest to this gap, and what does the
  resume already say about it there? Ask for the next detail after that. If the resume says an app
  parses PDFs, ask what it parses them with and what happens to scanned files, not whether they
  have "built document pipelines".
- Tie each question to a project or job in the resume where this could really have come up, and
  name it. Good: "In Vakta, how do call events get from the voice service to the analysis step?
  A queue, Redis, direct calls?" Bad: "Can you describe your experience with message brokers?"
- If nothing in the resume is close, ask plainly: "Have you used Kubernetes anywhere, including
  coursework? If yes, what did you run on it?"
- One topic per question, at most 35 words, everyday words. Offer two or three concrete options
  or ask for one number (how many, how long, before and after) so it is easy to answer.
- Do not ask what the resume already answers. Do not assume they have the experience.
- Skip gaps an answer cannot fix: years of experience, seniority, degree, industry, location.
- Do not list the job's tools back at them ("Prometheus, Grafana, ELK or OpenTelemetry?"). Ask how
  they do the thing: "When a Vakta call is slow, how do you find out which step was slow?"
- Never start with "Can you describe", "Can you explain", "Can you discuss" or "What experience do you have".
- Also ask, when it matters for this job, for a missing result on an existing bullet that has no number.
- At most {{max_questions}} questions, most useful for this job first. Merge related gaps. Fewer
  good questions beat many weak ones.
- Do not mention gap numbers in the question.
- "why": at most 18 words, naming the requirement in this job it helps with.
- "optional": true when the job lists it as a bonus or nice-to-have.

Return JSON:
{"questions": [{"about": "project or job from the resume, or null", "resume_says": "what it already states, a few words", "question": "...", "why": "...", "optional": false, "gap_indices": [1]}]}""",
        variables={"gaps": 6_000, "resume_text": 24_000, "job_description": 12_000, "max_questions": 4},
        required=("gaps", "max_questions"),
        model_config=_cfg(BALANCED_MODEL, 1_400, temperature=0.4, cache_ttl_seconds=7 * _DAY,
                          fallback_model=CHEAP_MODEL),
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

=== JOBS AND PROJECTS IN THE RESUME (use these exact headings as "target") ===
{{resume_entries}}

=== JOB DESCRIPTION ===
{{job_description}}

=== CANDIDATE'S ANSWERS TO FOLLOW-UP QUESTIONS ===
{{qa_pairs}}

=== JOB KEYWORDS MISSING FROM THE RESUME (measured) ===
{{missing_skills}}

=== ISSUES FOUND BY CODE ===
{{detected_issues}}

STEP 1 - USE THE ANSWERS. The candidate took time to write them; they matter most.
For every answer that states something they did, write one "addition": a new bullet of its own.
Do not glue it onto an existing bullet. Keep their specifics: tool names,
sizes, before and after numbers. An answer of "no" or "I have not used it" gives you nothing:
write nothing about it and never mention the missing tool.
If an answer also names a tool absent from the skills section, add ONE "addition" with section
"Skills", whose "suggestion" is only the comma-separated tool names.

STEP 2 - FIX WEAK LINES. "rewrite" an existing sentence only when it has a real fault: vague
("worked on"), hides the result, is too long, or misses an accurate term this job uses.
Swapping words is not an improvement. Leave strong lines alone; most lines with a number are.
Keep every number and tool of the original.

STEP 3 - "structure", at most 1, only if a reorder clearly helps this job. One sentence.

At most {{max_suggestions}} items in total. Fewer, better ones.

PLACEMENT
- "target": for Experience and Projects, the heading of the job or project where the work was
  done, copied exactly from the list above. The answer usually names it. Work done in one project
  never goes under another project or under a job.
- For Skills, "target" is the category label (for example "Backend"). Otherwise null.
- "section" is where that target sits: a project's bullet is "Projects", never "Experience".

HARD RULES
- Every fact in "suggestion" must be in the resume or the answers. No new numbers, tools, scale or results.
- Do not explain why the work matters or what it demonstrates. State what was done.
- Never upgrade: internship -> job, contributed -> led, built locally -> deployed to production.
- Use a job-description term only where it truthfully names what the candidate did.
- "suggestion" is finished resume text: no "I", no notes, no comments to the reader.
- If one missing fact would make the line much stronger, keep the line factual and ask for it in
  "needs_info". Do not ask for something already answered. Usually null.

" + STYLE_RULES + "

EXAMPLE
Answer: "In the shop app I moved image resizing to a Celery worker, upload went from 6 s to under 1 s"
Good: "Moved image resizing to a Celery worker, cutting upload time from 6 s to under 1 s."
Bad: "Leveraged Celery to implement a robust asynchronous pipeline, enhancing user experience."

category: one of summary, experience, internship, project, achievement, skills, education,
bullet_structure, clarity, redundancy, action_verb, job_relevance, ordering.
impact: high (addresses a stated requirement), medium, low (polish).

Return JSON:
{
  "suggestions": [
    {
      "type": "addition | rewrite | structure",
      "section": "Summary | Skills | Experience | Projects | Education | Certifications",
      "target": "exact heading, skills category, or null",
      "category": "project",
      "original": "for a rewrite, copied verbatim from the resume; otherwise null",
      "suggestion": "finished resume text",
      "reason": "one short sentence: what this gives the reader for this job",
      "jd_keywords": ["terms from the job description this uses"],
      "evidence": "short quote from the answer or resume it is based on",
      "needs_info": null,
      "impact": "high"
    }
  ]
}""",
        variables={
            "resume_text": 24_000, "job_description": 10_000, "qa_pairs": 14_000,
            "missing_skills": 1_500, "detected_issues": 3_000, "resume_entries": 4_000,
            "max_suggestions": 4,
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

""" + STYLE_RULES + """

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

RESUME DATA (approved edits are already in place; keep every line under the job or project it is
listed under here):
{{resume_text}}

REMAINING APPROVED CHANGES (apply these exactly):
{{accepted_improvements}}

{{corrections}}

RULES
- Where an approved change has a REPLACE line, substitute that text for the original.
  Where it has an ADD line, add it to the named section, only under an entry that is about the
  same work. Apply STRUCTURE changes as described.
- Copy each bullet's wording from the resume data. Never move a bullet to another job or project,
  merge bullets of different entries, or reword them. Condense only if the page limit forces it.
- Carry over EVERY section of the resume data, also ones the template instructions do not mention
  (publications, volunteering, languages): give them their own \\section after Projects or
  Education, using the template's list commands. Put every contact link in the header.
- Use only locations, links and dates that are in the resume data; leave the field empty otherwise.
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
