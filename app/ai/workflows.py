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
BUILTIN_VERSION = 6
BUILTIN_LABEL = f"builtin-{BUILTIN_VERSION}"

# Routing tiers. Chosen from measured runs (docs/TRANSFORMATION.md, "AI cost"):
#   CHEAP    extraction, classification, structured analysis, single-sentence rewrites
#   BALANCED writing tasks where the cheap tier measurably invented content
#   STRONG   automatic fallback when the balanced model fails or is unavailable
CHEAP_MODEL = "gpt-4o-mini"
BALANCED_MODEL = "gpt-4.1-mini"
STRONG_MODEL = "gpt-4o"
#   WRITER   suggestions: scored higher by the judge, invents less and is twice as fast as BALANCED
WRITER_MODEL = "gpt-4.1"
#   REVIEW   second pass over the assembled draft; every change it makes is checked by code
REVIEW_MODEL = "gpt-5.4-mini"
#   JUDGE    a stronger, different model than the ones that write, so it does not grade its own work
JUDGE_MODEL = "gpt-5.4"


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
         timeout_seconds: int = 40, max_retries: int = 2, **options: Any) -> dict[str, Any]:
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
            "One call: rubric sub-scores for ATS readiness and job match, and both summaries. The gaps and the "
            "keyword and skill scores come from the Job Requirements step; code adds up the totals."
        ),
        system_prompt=(
            "You are a strict, senior ATS evaluator and resume coach. You score with ruthless "
            "honesty and never inflate scores. Respond ONLY with a JSON object matching the schema."
        ),
        user_prompt_template="""Compare the resume with the job description.

=== RESUME ===
{{resume_text}}

=== JOB DESCRIPTION ===
{{job_description}}

=== MEASURED FACTS (computed by code - trust them, do not recount) ===
{{deterministic_findings}}

{{score_guidance}}

RUBRIC - give each item an integer inside its range. Do NOT add them up; code does that.
Judge every item on its own. 0 means nothing at all supports it, which is rare for seniority and industry: a
candidate one level below the job, or from a neighbouring industry, gets about half the points.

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

Return JSON:
{
  "gaps": ["3 to 10 specific things the job asks for and the resume lacks or hardly shows ('No mention of CI/CD pipelines', not 'missing DevOps')"],
  "ats": {"headings": <0-15>, "parse_safety": <0-10>, "consistency": <0-10>, "quantified": <0-20>, "keywords": <0-25>, "language": <0-10>, "contact": <0-10>},
  "fit": {"level": "one short sentence: the candidate's level against the level of this job",
          "industry": "one short sentence: the fields the candidate worked in against the field of this job"},
  "match": {"hard_skills": <0-30>, "domain": <0-15>, "experience": <0-20>, "seniority": <0-15>, "industry": <0-10>, "education": <0-10>},
  "formatting_issues": ["short, specific issue", "..."],
  "resume_summary": "2-3 sentences",
  "jd_summary": "2-3 sentences"
}""",
        variables={
            "resume_text": 24_000, "job_description": 12_000,
            "deterministic_findings": 4_000, "score_guidance": 1_500,
        },
        required=("resume_text", "job_description"),
        model_config=_cfg(CHEAP_MODEL, 1_800, temperature=0.0, cache_ttl_seconds=7 * _DAY),
        output_schema={"type": "json", "required": ["ats", "match", "resume_summary", "jd_summary"]},
    ),
    WorkflowSpec(
        key="job_requirements",
        name="Job Requirements",
        group="ATS analysis",
        description=(
            "Reads the whole job post and lists the few things a recruiter would really look for, with the words of the "
            "resume that show each one. Runs next to the analysis; code looks every item up in the resume."
        ),
        system_prompt=(
            "You are a recruiter in the field of this job. You turn a wordy job post into the short checklist you would "
            "hold next to a resume, then go through the resume with it. Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Make the checklist for this job, then check the resume against it.

=== JOB POST ===
{{job_lines}}

=== RESUME ===
{{resume_text}}

THE CHECKLIST: 6 to 16 items, as many as the post really asks for, the most important first.
- An item is something one line of a resume can show: a tool, a technique, a kind of work, a field, years, a degree.
  Test: can you picture the resume line that proves it? If not, it is not an item.
- Behind a slogan is often a real thing. Name that thing: "AI-native practices", "AI copilots" and "AI-assisted
  development" are together one item, "AI coding tools"; "safe releases" is "CI/CD" or "automated tests".
  Where nothing real is behind it ("accelerate delivery without compromising quality", "strong foundation in
  engineering", "production-ready software", "best practices", "work with architects"), leave it out.
- Things that mean the same are one item, however often the post says them. Years of experience are one item.
  Full-stack, front-end and back-end development are one item when the post also names the frameworks.
- Tools are separate items ("CI/CD", "GraphQL", "SQL"), unless the post accepts any one of them
  ("React / Angular / Vue.js", "Java (Spring Boot) or .NET"): that is one item, met by any one of them.
- Miss no named tool, language or platform.

EACH ITEM
- "requirement": a plain name of 1 to 5 words, as a person would say it ("Java with Spring Boot", "React or Angular",
  "AI coding tools"). No labels such as "Backend:", no adjectives.
- "asks": the words of the job post that ask for it, copied exactly.
- "kind": "tool" (a named product, language or platform), "skill" (a technique), "duty" (work to be done),
  "knowledge" (a field), "experience" (years), "education" (degree or certificate).
- "terms": 2 to 6 names, each of which would prove the item ON ITS OWN if it stood in a resume. First the job's own
  word. Then other names, products and usual phrases for the same thing ("CI/CD": "GitHub Actions", "Jenkins"; "LLM integration": "OpenAI API",
  "LangChain", "Claude"; "AI coding tools": "GitHub Copilot", "Cursor", "Claude Code"). For a choice, every accepted option. Never a broader word: "Java" does not prove Spring
  Boot, "web" does not prove full-stack, a certificate course does not prove work.
- "must": false when the post calls it a plus, preferred, additional or nice to have; otherwise true.
- "evidence": the words of the resume that show it, copied exactly, or null. Read every job, project, publication and
  the skills list. The resume may say it in other words: FastAPI services are "REST APIs"; a React and FastAPI
  product is "full-stack development"; calling Claude in a voice pipeline is "LLM integration".
- "status": "shown" when a job or project shows it in use, "partial" when it is there but thin for this job, "listed"
  when it is only named under skills, summary or certificates, "absent" when it is nowhere.
  Look at the jobs and projects, their heading lines too, BEFORE the skills list, and take the evidence from there. A
  live product with a React front end and a FastAPI back end shows front-end, back-end, full-stack and REST API
  work, and a voice agent built on Claude shows LLM applications: "shown", never "listed".
- "gap": for partial, one sentence of at most 18 words to the candidate: what the line does not say yet. Else null.
- "closest": for absent and listed, a thing of the SAME FAMILY that the resume shows in use, at most 8 words: another
  back end for a back end ("FastAPI back ends in Python"), another cloud for a cloud. Most items have none: null.
  Excel is not close to Google Analytics, a tech fest is not close to product work.

Return JSON:
{"requirements": [{"requirement": "...", "asks": "...", "kind": "tool", "terms": ["...", "..."], "must": true, "evidence": "... or null", "status": "shown", "gap": null, "closest": null}]}""",
        variables={"resume_text": 24_000, "job_lines": 12_000},
        required=("resume_text", "job_lines"),
        model_config=_cfg(REVIEW_MODEL, 5_000, temperature=0.0, cache_ttl_seconds=7 * _DAY,
                          fallback_model=BALANCED_MODEL),
        output_schema={"type": "json", "required": ["requirements"]},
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
            "You are a hiring manager in the candidate's field who has read the candidate's resume closely. You ask short, "
            "specific questions about their real work to find experience they left out. "
            "Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Write questions that close the gaps between this resume and this job.
The answers become resume bullets, so each question must be answerable with a fact.

RESUME:
{{resume_text}}

JOB DESCRIPTION:
{{job_description}}

GAPS FOUND (numbered, most important first):
{{gaps}}

UNCLEAR LINES (found by code):
{{unclear_lines}}

WHAT TO ASK
1. Work down the numbered gaps in order. Every gap gets a question, and the question names the missing thing in
   the job's own words, so the candidate sees at once what it is about. Give its number in "gap_indices".
   Put two gaps in one question only when they belong to the same piece of work (Docker and AWS).
   - Not in the resume: ask openly whether they have worked with it in ANY project or job, also one that is not on
     the resume, and what they did with it: "Have you used GraphQL in any project, even one that is not on your
     resume? If yes, what did you build with it?" Never tie it to one project: they may have used it elsewhere.
     Add two or three examples of what counts only when the name alone is unclear ("AI coding tools such as Copilot
     or Cursor"). "about": null. Write the question so even when you can guess the project.
   - Only named in the skills: ask where they used it and for what.
   - There but thin: ask for the one detail the gap says is missing.
2. Then ALWAYS three to five questions about what is UNCLEAR in the resume, the work closest to this job first. Start from the
   lines listed below. Then go through the jobs and projects: where can a reader not tell what the thing does, what
   the candidate did themselves, who uses it, or what came of it? Quote or name the unclear part, so they know what
   you mean: "Your resume says you 'improved model performance'. Which measure went up, from what to what?"
   "gap_indices": []. Never ask here about something the gaps already cover.

HOW TO ASK
- First find the place: which project or job in the resume is closest to this gap, and what does the
  resume already say about it there? Ask for the next detail after that. If the resume says
  "handled vendor payments", ask how many vendors and what happens when an invoice does not match,
  not whether they have "accounts payable experience".
- For a gap that the resume touches on, tie the question to the project or job where it stands, and
  name it. Good: "In the clinic app, how does a new booking reach the reminder service? A queue, a
  cron job, a direct call?" Good: "On the night shift, how many patients were yours, and how many were
  on monitors?" Bad: "Can you describe your experience with patient care?"
- One topic per question, at most 35 words, everyday words. Offer two or three concrete options
  or ask for one number so it is easy to answer.
- Ask only for a number a recruiter would care about: people, money, time, volume, error rate, accuracy. Never
  how many charts, queries, tests, tools, endpoints or entries there were.
- Ask for the size of the work or for what changed, not both in one question.
- The answer must be worth a line in the resume. "What did you prepare first?" is not; "How many days did
  closing take, and is it faster than before?" is.
- Name at most two tools in a question, and never test the candidate's knowledge.
- Do not ask what the resume already answers. Do not assume they have the experience.
- Skip only gaps an answer cannot fix: years of experience, seniority, degree, industry, location.
- Name the gap the way a person talks: "Did you use Copilot, Cursor or Claude Code while building it?", not "which
  AI-native practices did you use".
- Do not list the job's tools back at them ("Tally, SAP, Zoho or QuickBooks?").
- Never start with "Can you describe", "Can you explain", "Can you discuss" or "What experience do you have".
- At most {{max_questions}} questions, in the order of the gaps.
- Do not mention gap numbers in the question.
- "why": at most 18 words, written to the candidate, naming what this job asks for: "This job asks for month-end
  closing, and a number makes yours stand out." Never "To assess", "To verify", "Checks" or "Finds".
- "optional": true when the job lists it as a bonus or nice-to-have.

Return JSON:
{"questions": [{"about": "project or job from the resume, or null", "resume_says": "what it already states, a few words", "question": "...", "why": "...", "optional": false, "gap_indices": [1]}]}""",
        variables={"gaps": 6_000, "resume_text": 24_000, "job_description": 12_000, "unclear_lines": 3_000, "max_questions": 4},
        required=("gaps", "max_questions"),
        model_config=_cfg(REVIEW_MODEL, 2_000, temperature=0.4, cache_ttl_seconds=7 * _DAY,
                          fallback_model=BALANCED_MODEL),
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

=== WHAT THIS JOB ASKS FOR, AND WHERE THE RESUME STANDS (checked by code) ===
{{requirements}}

=== JOB KEYWORDS MISSING FROM THE RESUME (measured) ===
{{missing_skills}}

=== ISSUES FOUND BY CODE ===
{{detected_issues}}

Work like this. Take the must-haves above that are "only listed", "thin" or "NOT in the resume" and look for proof
in the answers and in the resume's own lines. Where there is proof, a bullet must name that must-have in the job's
words: that is what raises the match. Where there is none, leave it out everywhere.
Few strong changes beat many small ones: the candidate reads and decides on every single one.

STEP 1 - SUMMARY. Write one item with section "Summary": two or three sentences, 35 to 60 words,
that replace the current summary or objective. It opens with who the candidate is ("AI Engineer with ..."), never
with a verb, and keeps the strongest facts and numbers of the current one. If the current summary already names the
role, real results and what this job asks for, leave it out: a good summary is not rewritten for the sake of it.
Tools used to write code (Copilot, Cursor) do not belong in it; where the job asks for them they get a bullet. Each is a whole sentence with a verb, not a list of topics:
"AI engineer with 2 years in support chatbots who builds RAG pipelines in Python." Name the candidate's real role or field in the closest
truthful term this job uses, and the setting they work in. Then name, in the job's own words, the four to
six must-haves they really cover. End with their one or two results that matter most for this job, with
the numbers exactly as given: never compute a percentage or a total yourself. Do not write "seeking", "looking for", "passionate", "hardworking", "team player".
State years of experience only if the resume states them. Call the candidate by the title they have held, never
by the title of this job. The employer's product, market and teams are not the candidate's ("for a SaaS company",
"consumer brand", "with design and sales teams"): never copy them.

STEP 2 - USE THE ANSWERS. The candidate took time to write them; they matter most.
Every answer that states something they did must show up in a bullet, with its specifics: names of
tools, methods and systems, sizes, before and after numbers.
- If the resume has a weak line about the same work ("Handled email newsletters"), "rewrite" that
  line with the facts from the answer. Do not leave the weak line next to a new strong one.
- Otherwise write an "addition". Additions to a job or project come from the answers only: a tool that merely
  stands in the skills list is no proof of where or how it was used.
- An answer about a project that is not in the list of jobs and projects above (its question starts with
  "[New project]", or the answer names another project) becomes ONE item: "type": "addition", "section": "Projects",
  "category": "new_project", "target": null. "suggestion" is several lines: first "Project name | the tools the
  answer names", then one to three bullets, each on its own line, only with facts from that answer. Use the name the
  candidate gives; without one, a plain one from their words ("Inventory app"). Never put such work under a
  project that is already in the resume.
- An answer with two separate results becomes two bullets.
- An answer of "no" or "I have not used it" gives you nothing: never mention the missing thing.

STEP 3 - WEAK LINES. Go through every remaining line of every entry, and handle every line listed under
"ISSUES FOUND BY CODE".
- Duty only ("Responsible for...", "Did documentation"): rewrite it with facts from the resume or the
  answers. If there are none, do not pad it with plausible detail ("in line with protocols", "to
  update plans"): remove it (step 5) when the entry has better lines, else leave it.
- Over 30 words, or two unrelated facts in more than 20 words: "rewrite" as two bullets, separated by a line
  break inside "suggestion". Keep every number and name. Never split a shorter line.
- The job's own term fits what they did but is missing: use it in the bullet. Example: the job says
  "patient education", the line says "taught families": write "patient education".
- Keep the candidate's share of the work: "Helped with" and "Assisted" stay help ("Helped write unit tests in
  PyTest"), "Responsible for" becomes "Ran" or "Maintained", never "Owned" or "Led".
- Otherwise leave the line alone. Swapping words is not an improvement. Education and certificates stay as they are.

STEP 4 - SKILLS. One "addition" with section "Skills": comma-separated names only, for tools, methods
and competencies this job asks for that the candidate's resume or answers prove, and that the skills
section lacks: also what a project plainly shows but the skills section never names. Use the job's wording. Each needs proof: a job requirement the candidate never mentions
stays out, here and in the summary. No soft skills, no result names such as "ROAS".

STEP 5 - ORDER AND CUTS, type "structure", at most 3:
- To remove a line that is empty of facts, repeated, or irrelevant to this job (hobbies, soft-skill
  claims): put the line in "original", copied verbatim, and say in "reason" why the resume is better without it.
  The candidate decides. Never remove a line that touches anything this job asks for. Never remove a real result, a job, a project,
  a degree or a certification.
- To put the most relevant job or project of a section first: its heading in "target". Never reorder
  jobs that are dated; only projects.
- Only if the experience is an internship or unrelated and the projects fit this job much better: section
  "Projects", target null, to put Projects above Experience.

At most {{max_suggestions}} items in total.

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
- Every bullet starts with a verb in the past tense ("Processed", "Filed"), for the current job too.
- Each "original" is used once, and its rewrite is about the same work. Never put a different fact in its place.
- Never add how or why a thing was done unless the material says so for that same line ("by preparing documents",
  "tracking engagement", "with the sales team").
- "suggestion" is finished resume text: no "I", no notes, no comments to the reader.
- Never write the same fact in two bullets.
- If one missing fact would make the line much stronger, keep the line factual and ask for it in
  "needs_info". Do not ask for something already answered. Usually null.

""" + STYLE_RULES + """

EXAMPLES (from other people; never reuse their facts)
Line: "Responsible for stock." Answer: "I counted 1,200 items weekly in Zoho, losses went from 4% to 1%"
Good: "Counted 1,200 stock items a week in Zoho Inventory, cutting losses from 4% to 1%."
Bad: "Leveraged Zoho to ensure robust inventory management, enhancing operational efficiency."
Answer: "In the shop app I moved image resizing to a Celery worker, upload went from 6 s to under 1 s"
Good: "Moved image resizing to a Celery worker, cutting upload time from 6 s to under 1 s."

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
      "original": "for a rewrite or a removal, copied verbatim from the resume; otherwise null",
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
            "missing_skills": 1_500, "detected_issues": 8_000, "resume_entries": 4_000, "requirements": 5_000,
            "max_suggestions": 4,
        },
        required=("resume_text", "max_suggestions"),
        model_config=_cfg(WRITER_MODEL, 5_000, temperature=0.3, cache_ttl_seconds=_DAY,
                          fallback_model=BALANCED_MODEL, max_suggestions=14),
        output_schema={"type": "json", "required": ["suggestions"]},
    ),
    WorkflowSpec(
        key="resume_review",
        name="Resume Draft Reviewer",
        group="Suggestions",
        description=(
            "Second pass of the suggestion step: reads the resume with all suggestions applied, the way a "
            "strict recruiter would, and corrects weak, repeated or badly aimed lines. Checked in code."
        ),
        system_prompt=(
            "You are a strict recruiter in the candidate's field doing the last edit of a resume before "
            "it is sent. You fix what would make you hesitate and leave the rest alone. You use only facts from the "
            "candidate's material. Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Correct this draft for this job.

=== DRAFT RESUME ===
{{draft_resume}}

=== JOB DESCRIPTION ===
{{job_description}}

=== CANDIDATE'S MATERIAL (the only facts you may use) ===
{{candidate_material}}

=== JOBS AND PROJECTS (exact headings for "target") ===
{{resume_entries}}

=== WHAT THIS JOB ASKS FOR, AND WHERE THE ORIGINAL RESUME STOOD ===
{{requirements}}

=== JOB TERMS THIS MATERIAL DOES NOT PROVE (never write them) ===
{{unproven_terms}}

=== MUST BE HANDLED (a proposed fix is advice: use it only where the material supports every word) ===
{{must_fix}}

Check in this order:
1. Must-haves. For each requirement of the job that the material proves, is it named in the job's own words
   in a bullet that shows it in use? If a bullet describes it in other words, reword that bullet with the
   job's term, original bullets included (the job says "inventory control", the line says "counted stock
   weekly": write "Ran weekly inventory control counts"). If no bullet shows it and the material has it, add one.
2. Summary: 35 to 60 words in two or three full sentences. First the field this job hires for, with the setting and the
   size of the work. Then the must-haves the candidate really covers, in the job's own words, told as work they did
   ("Built the call platform on FastAPI and Redis, with RAG over the call history"), not as a list of topics.
   Then one or two results with their numbers. Every sentence has a verb ("Accountant who runs ..."), no fragments. Leave a summary that does this alone; never make it
   shorter or more general. A number belongs to one piece of work: never attach it to another
   ("voice agents and a shop used by 500 people" is false when only the shop has 500 users).
3. Every bullet. What was done, how, and the number or the result the material gives. Put a result in the same bullet
   as the work that produced it: "Ran 3 tests a month" and "Raised conversion to 2.6% in one test" belong
   together. Two unrelated facts belong apart: put them on two lines inside "new". Cut a trailing "measured on..."
   or "improved..." that gives no figure. Where bullets share one mould ("Achieved X, by doing Y"),
   turn them round in different ways: "Did Y and got X", "X after Y", or two short lines. Write shorthand out ("scoring and PDFs" -> "scoring and PDF export").
4. Repetition. The same fact in two bullets: keep the better one, remove the other.
5. Everything under MUST BE HANDLED: rewrite the line with real facts, or remove it if the material has none
   and it is not the only sign of something this job asks for.
6. Project order. "projects_last": headings of projects that say little for this job while others say a lot,
   least relevant last. Empty when all fit or the order is already right.
   "leave_out": at most one project (its heading) and one publication (its full text, copied) that have nothing to
   do with this job, only when stronger ones remain. The candidate decides. Else an empty list.

Rules
- Keep every number, name and tool of a line you rewrite, unless it moves to another line you return.
- Never add a requirement the material does not prove, a computed number, or plausible filler.
- Do not touch lines that are already good: the candidate has to read and approve every change you make. Do not
  remove jobs, projects, degrees, papers or results, and no line that touches something this job asks for.
- Keep the candidate's share of the work: "helped" stays help. Never "Owned" or "Led" unless the material says so.
  Call the candidate by a title they have held, never by the title of this job.
- At most 12 changes. Cover every item under MUST BE HANDLED before anything else.

""" + STYLE_RULES + """

Return JSON:
{"changes": [{"line": "the draft line exactly as it stands, or null for a new bullet", "new": "the corrected text, or null to remove the line", "section": "Summary | Experience | Projects", "target": "exact heading for a new bullet, else null", "reason": "one short sentence"}],
 "projects_last": [], "leave_out": []}""",
        variables={"draft_resume": 26_000, "job_description": 10_000, "candidate_material": 40_000,
                   "resume_entries": 4_000, "must_fix": 8_000, "unproven_terms": 1_500, "requirements": 5_000},
        required=("draft_resume", "job_description", "candidate_material"),
        model_config=_cfg(REVIEW_MODEL, 5_500, temperature=0.2, cache_ttl_seconds=_DAY,
                          fallback_model=WRITER_MODEL),
        output_schema={"type": "json", "required": ["changes"]},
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
  merge bullets of different entries, or reword them. Never shorten them.
- Carry over EVERY section of the resume data, also ones the template instructions do not mention
  (publications, volunteering, languages): give them their own \\section after Projects or
  Education, using the template's list commands. Put every contact link in the header.
- Keep the order the data has: if Projects comes before Experience there, print it first, whatever
  the template says, and keep the order of entries.
- Print each place once: if the school or company name already contains the city, leave the location field empty.
- End every skills category label with a colon ("Backend:").
- Use only locations, links and dates that are in the resume data; leave the field empty otherwise.
- Do not add any achievement, number, tool or claim that is not in the resume data or the
  approved changes. Do not drop real content: keep every grade, percentage, date and number.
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
        key="resume_judge",
        name="Resume Judge",
        group="Final validation",
        description=(
            "Tough review of a finished resume against the job and the candidate's own material. "
            "Sends weak drafts back to the reviewer in the suggestion step; also python -m app.ai.judge."
        ),
        system_prompt=(
            "You are a tough senior recruiter who also configures applicant tracking systems. You "
            "reject most resumes. You mark what is on the page, never what you assume, and you give "
            "no credit for effort. Respond ONLY with a JSON object."
        ),
        user_prompt_template="""Mark this finished resume for this job.

=== FINISHED RESUME (text as an ATS extracts it) ===
{{final_resume}}

=== JOB DESCRIPTION ===
{{job_description}}

=== THE CANDIDATE'S OWN MATERIAL (original resume and answers: the only true facts) ===
{{candidate_material}}

First list the job's must-have requirements. Decide for each whether the candidate's material truly covers it.

MARKS, 0 to 10 each, half marks allowed:
  keywords  - of the requirements the candidate truly covers, how many are named in the job's own
              terms and shown in use in a bullet, not only listed under skills.
  evidence  - bullets say what was done, how, and with what result or size. Duties, vague claims
              and bullets without anything checkable lose marks.
  relevance - the summary is written for this job, and the experience that matters most for it is
              seen first. Space spent on irrelevant detail loses marks.
  clarity   - one idea per bullet, correct grammar, varied plain verbs, no filler, no stock AI
              phrases, no repetition.
  format    - standard section headings, consistent dates, complete contact details, sensible order.

SCALE: 5 = average resume, rejected. 6 = decent, usually rejected. 7 = good, clear faults left.
8 = strong, you would shortlist it. 9 = among the best few you see in a year. 10 = no fault found.
Give 8 or more only if you would defend it to a hiring manager. Every mark below 9 needs at least
one entry in "problems".

- A requirement the candidate does not have lowers "job_fit" only. Never ask for it to be added.
- "problems": quote the exact words, say what is wrong, and give a fix that uses only the
  candidate's material. If the needed fact is not there, set "fixable" to false.
- "unsupported_claims": short strings, each quoting a statement that appears NOWHERE in the candidate's
  material. The answers are as true as the original resume: a fact from an answer is supported, also
  when the original resume did not have it. Moving, rewording or listing it under skills is not a new
  claim. Leave the list empty if there is none; never list something to say it is supported.
- "job_fit": 0 to 10, the share of must-haves the candidate truly has.

Return JSON:
{"requirements": [{"requirement": "...", "candidate_has_it": true, "shown_in_resume": true}],
 "problems": [{"criterion": "evidence", "quote": "...", "problem": "...", "fix": "...", "fixable": true}],
 "unsupported_claims": [], "missing_requirements": ["..."], "job_fit": 0,
 "marks": {"keywords": 0, "evidence": 0, "relevance": 0, "clarity": 0, "format": 0}}""",
        variables={"final_resume": 24_000, "job_description": 12_000, "candidate_material": 40_000},
        required=("final_resume", "job_description", "candidate_material"),
        model_config=_cfg(JUDGE_MODEL, 9_000, temperature=0.0, timeout_seconds=90),
        output_schema={"type": "json", "required": ["marks", "problems", "unsupported_claims", "job_fit"]},
    ),
    WorkflowSpec(
        key="ai_writing_check",
        name="AI Writing Check",
        group="Final validation",
        description="Says how much a finished resume reads as written by an AI, and which lines give it away.",
        system_prompt=(
            "You are a recruiter who reads hundreds of resumes a week and has a sharp ear for text that "
            "ChatGPT wrote. You judge wording and rhythm, not content. Respond ONLY with a JSON object."
        ),
        user_prompt_template="""How likely is it that an AI wrote these resume lines?

=== LINES ===
{{sentences}}

Signs of AI: stock verbs and adjectives, claims of importance instead of facts, every line built the same way,
lines of equal length, neat groups of three, endings that explain the benefit, summaries that could describe anyone.
Signs of a person: odd specifics, names of real tools and places, uneven lines, plain or clumsy wording, blunt facts.
Short lines that start with a past-tense verb are normal in every resume and prove nothing. Good grammar proves nothing.

"ai_score": 0 = surely a person, 25 = probably a person, 50 = cannot tell, 75 = probably AI, 100 = surely AI.
"lines": at most 8 lines that sound most like AI, copied exactly, each with the words or pattern that give it away.

Return JSON:
{"lines": [{"text": "...", "why": "..."}], "ai_score": 0}""",
        variables={"sentences": 20_000},
        required=("sentences",),
        model_config=_cfg(JUDGE_MODEL, 1_500, temperature=0.0, cache_ttl_seconds=_DAY, fallback_model=WRITER_MODEL),
        output_schema={"type": "json", "required": ["ai_score"]},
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
