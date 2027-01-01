"""The judge, the review pass and the changes to structure they rely on."""
from __future__ import annotations

import pytest

from app.ai import ai_check, edits, engine, judge, prompts, style
from app.ai.workflows import list_workflows
from app.models import QAPair
from app.services import gpt_service
from tests.test_resume_edits import JD, RESUME, answer_with, sug

THIRD = RESUME.replace("PUBLICATIONS", "Leaf Finder | Python\n• Sorted 900 leaf photos by species.\nPUBLICATIONS")


@pytest.fixture(autouse=True)
def _reset():
    prompts.invalidate_cache()
    engine.invalidate_settings()
    yield
    engine.set_transport_for_tests(None)
    prompts.invalidate_cache()
    engine.invalidate_settings()


def build(*items, resume=RESUME, extra="", jd=JD):
    return gpt_service.build_suggestions(list(items), resume_text=resume, source_text=resume + "\n" + extra,
                                         answers=extra, limit=20, jd_text=jd)


def add(text, **kw):
    return {"type": "addition", "section": "Projects", "target": "CallDesk", "suggestion": text, **kw}


def test_no_prompt_contains_unfilled_code():
    for spec in list_workflows():
        assert "STYLE_RULES" not in spec.user_prompt_template + spec.system_prompt, spec.key


# --- judge -------------------------------------------------------------------
def marks(value):
    return {name: value for name in judge.WEIGHTS}


def test_judge_computes_the_total_and_caps_invented_claims():
    assert sum(judge.WEIGHTS.values()) == pytest.approx(1)
    good = judge.verdict_from({"marks": marks(8.5), "job_fit": 4, "problems": [], "unsupported_claims": []})
    assert good.score == 8.5 and good.passed and good.job_fit == 4
    assert not judge.verdict_from({"marks": marks(8)}).passed  # the mark is "more than 8"
    invented = judge.verdict_from({"marks": marks(9), "unsupported_claims": ["Led a team of 25"]}, RESUME)
    assert invented.score == judge.UNSUPPORTED_CAP and not invented.passed


def test_judge_ignores_only_claims_one_sentence_supports():
    material = "• Built a shop used by 500 people.\n• Built voice agents that take calls."
    verdict = judge.verdict_from({"marks": marks(9), "unsupported_claims": [
        "shop used by 500 people", "voice agents used by 500 people", "shop used by 900 people"]}, material)
    assert verdict.unsupported == ["voice agents used by 500 people", "shop used by 900 people"]


# --- structure ---------------------------------------------------------------
def names(text):
    return [e.name.split(" ")[0] for e in edits.resume_entries(text)]


def test_projects_move_and_leave():
    def apply(text, **kw):
        [item] = build({"type": "structure", "section": "Projects", "suggestion": text, **kw}, resume=THIRD)
        out, left = edits.apply_changes(THIRD, [item.model_copy(update={"status": "accepted"})])
        assert not left
        return item, names(out), out

    item, order, _ = apply("first", target="FindIt (RAG)")
    assert order == ["Research", "FindIt", "CallDesk", "Leaf"] and "first under Projects" in item.suggestion
    _, order, _ = apply("last", target="CallDesk")
    assert order == ["Research", "FindIt", "Leaf", "CallDesk"]
    _, order, _ = apply("Projects first")
    assert order == ["CallDesk", "FindIt", "Leaf", "Research"]
    item, order, out = apply("leave out", target="Leaf Finder")
    assert order == ["Research", "CallDesk", "FindIt"] and "900 leaf" not in out and "Longformer" in out
    assert item.validation.status == "needs_confirmation"  # "accept all" never drops a project
    item, _, out = apply("Remove", original="• Worked on call reports.")
    assert "call reports" not in out
    assert item.validation.status == "needs_confirmation" and item.target.startswith("CallDesk")  # never silent


def test_leaving_out_needs_enough_other_projects():
    assert build({"type": "structure", "section": "Projects", "target": "CallDesk", "suggestion": "leave out"}) == []


# --- wording -----------------------------------------------------------------
def test_summary_replaces_the_old_one_and_loses_unproven_job_terms():
    [item] = build({"type": "addition", "section": "Summary",
                    "suggestion": "Backend engineer for D2C voice and search products, using Python."},
                   jd="D2C company. Python.")
    assert item.type == "rewrite" and item.original.startswith("Backend engineer working")
    assert item.suggestion == "Backend engineer for voice and search products, using Python."
    assert item.validation.status == "verified"


def test_split_bullets_become_separate_lines():
    long = "Built a voice agent platform that answers calls in 6 languages."
    out, left = edits.apply_changes(RESUME, [sug(
        type="rewrite", original=long, suggestion="Built a voice agent platform.\nAnswered calls in 6 languages.")])
    assert not left and "• Built a voice agent platform.\n• Answered calls in 6 languages." in out
    two = build(add("• Used Redis Streams for call events.\n• Cut report time from 9 s to 2 s."),
                extra="I used Redis Streams for call events. Report time went from 9 s to 2 s")
    assert {s.suggestion for s in two} == {"Used Redis Streams for call events.", "Cut report time from 9 s to 2 s."}


@pytest.mark.parametrize("text", [
    "Completed documentation in accordance with hospital protocols.",  # plausible, never said
    "Ran the close process that I cut from 12 days to 5 days.",         # first person
])
def test_padding_and_first_person_are_dropped(text):
    assert build(add(text), extra="The close process went from 12 days to 5 days. Did documentation.") == []


def test_skills_need_proof():
    source = "Reranked the top 20 results with a cross-encoder. Automated the weekly report, and later on wrote " \
             "with two colleagues the first compliance checklist."
    assert style.is_backed("cross-encoder reranking", source)
    assert not style.is_backed("ECG interpretation", source)
    assert not style.is_backed("compliance automation", source)
    [item] = build(add("Redis Streams, Kafka, ECG interpretation", section="Skills"), extra="I used Redis Streams")
    assert item.suggestion == "Redis Streams"


def test_repeated_places_and_empty_links_leave_the_page():
    assert edits.drop_repeated_places(r"\resumeSubheading{City College, Pune}{Pune, India}{B.Sc}{2026}") == \
        r"\resumeSubheading{City College, Pune}{}{B.Sc}{2026}"
    kept = r"\resumeSubheading{City College}{Pune}{B.Sc}{2026}"
    assert edits.drop_repeated_places(kept) == kept
    header = r"a@b.com \;$\cdot$\; \href{}{LinkedIn}\end{center}\section{Summary}"
    assert "LinkedIn" not in edits.drop_empty_links(header, "a@b.com")


# --- review pass -------------------------------------------------------------
SUMMARY = "Backend engineer working on voice and search products in Python, FastAPI and Redis, with a call platform in 6 " \
          "languages and document search over 2,000 files."


def test_review_corrects_the_draft_through_the_same_checks(monkeypatch):
    first = {"suggestions": [
        {"type": "rewrite", "section": "Summary", "original": "x", "suggestion": SUMMARY},
        add("Used Redis Streams to pass call events to the report worker."),
    ]}
    review = {"changes": [
        {"line": "Backend & Infra: FastAPI, Redis, Docker", "new": "Backend: FastAPI", "section": "Summary"},
        {"line": SUMMARY, "new": "Engineer.", "section": "Summary"},
        {"line": "• Used Redis Streams to pass call events to the report worker.",
         "new": "• Used Redis Streams to pass 9,000 call events to the report worker.", "section": "Projects"},
        {"line": None, "new": "Built a voice agent platform in Python with FastAPI and Redis.", "section": "Projects",
         "target": "CallDesk"},
        {"line": "• Worked on call reports.", "new": None, "section": "Projects"},
    ]}
    seen = answer_with(first, review)
    result = gpt_service.generate_suggestions(RESUME, JD, [QAPair(
        question="How do events move?", answer="In CallDesk I used Redis Streams to pass call events to the report worker.")])
    texts = [s.suggestion for s in result.suggestions]
    assert len(seen) == 2 and "Kubernetes" in seen[1].split("DOES NOT PROVE")[1].split("===")[1]
    assert SUMMARY in texts  # neither a skills line nor a stub replaces it
    assert "Used Redis Streams to pass call events to the report worker." in texts  # the invented number is refused
    assert len([t for t in texts if "voice agent platform in Python" in t]) == 0    # said already
    assert 'Remove this line: "Worked on call reports."' in texts


def test_judge_round_is_optional_and_sends_faults_back(monkeypatch):
    monkeypatch.setattr(gpt_service, "JUDGE_ROUNDS", 1)
    verdict = {"marks": marks(7), "job_fit": 5, "unsupported_claims": [], "problems": [
        {"criterion": "evidence", "quote": "Worked on call reports.", "problem": "vague", "fix": "cut it", "fixable": True},
        {"criterion": "evidence", "quote": "x", "problem": "needs a number", "fix": "", "fixable": False}]}
    seen = answer_with({"suggestions": [add("Used Redis Streams for call events.")]}, {"changes": []}, verdict,
                       {"changes": [{"line": "• Worked on call reports.", "new": None, "section": "Projects"}]})
    result = gpt_service.generate_suggestions(RESUME, JD, [QAPair(question="q", answer="I used Redis Streams for call events.")])
    assert len(seen) == 4 and "vague" in seen[3] and "needs a number" not in seen[3]
    assert any(s.type == "structure" for s in result.suggestions)


# --- AI writing check --------------------------------------------------------
STOCK = """EXPERIENCE
• Spearheaded a comprehensive platform, enhancing scalability and operational efficiency.
• Leveraged machine learning to deliver actionable insights, driving better decisions.
• Orchestrated seamless pipelines, ensuring rapid, reliable, and consistent deployments.
• Championed robust best practices in code quality, fostering a culture of improvement."""
PLAIN = """EXPERIENCE
• Took over the nightly premium run after it failed 3 times in March 2019.
• On call one week in five, mostly for the claims side.
• Wrote the parser for the bordereaux files, which arrive as whatever Excel the broker had open that day
• Moved 41 batch jobs off the old AS/400 before the lease ran out"""


def test_ai_check_tells_stock_text_from_plain_text():
    answer_with({"ai_score": 90, "lines": [{"text": "Spearheaded", "why": "stock verb"}]})
    stock = ai_check.check_resume(STOCK)
    assert stock.score > 70 and not stock.passed and stock.lines[0]["why"] == "stock verb"
    answer_with({"ai_score": 10})
    plain = ai_check.check_resume(PLAIN)
    assert plain.score < ai_check.TARGET and plain.passed
    assert ai_check.lines_to_humanise(PLAIN) == []


def test_review_is_told_to_turn_repeated_sentence_shapes_round():
    lines = "\n".join(f"• Cut the time of job {n} by {n}0%, by adding a cache to step {n}." for n in range(1, 5))
    resume = RESUME.replace("• Worked on call reports.", lines)
    seen = answer_with({"suggestions": [add("Used Redis Streams for call events.")]}, {"changes": [
        {"line": "Cut the time of job 3 by 30%, by adding a cache to step 3.",
         "new": "Added a cache to step 3 and cut the time of job 3 by 30%.", "section": "Projects"}]})
    out = gpt_service.generate_suggestions(resume, JD, [QAPair(question="q", answer="I used Redis Streams for call events.")])
    assert seen[1].count("same sentence shape") == 3
    assert "Added a cache to step 3 and cut the time of job 3 by 30%." in [s.suggestion for s in out.suggestions]


def test_one_line_gets_one_rewrite():
    old = {"type": "rewrite", "section": "Projects", "original": "Worked on call reports."}
    out = build({**old, "suggestion": "Built the call reports in Python."},
                {**old, "suggestion": "Wrote the weekly call reports in Python."}, extra="I built and wrote weekly call reports")
    assert len(out) == 1


# --- templates ---------------------------------------------------------------
def test_dates_nobody_gave_are_removed():
    resume = "Shop App | Python\nIntern, Acme June - July 2025\nDiploma June 2023"
    body = r"\jobtitle{Shop App}{2023 -- Present}{Python} \jobtitle{Intern}{06/2025 -- 07/2025}{Acme}"
    out = edits.drop_invented_dates(body, resume)
    assert "Present" not in out and "06/2025 -- 07/2025" in out


def test_empty_icons_and_stray_breaks_are_removed():
    out = edits.tidy_layout("\\jobblock{Shop}{}{}\n\\hfill\\faCalendar\\ \n\\\\\n\\begin{itemize}\\item a\\end{itemize}")
    assert "faCalendar" not in out and "\\\\" not in out and "\\begin{itemize}" in out
    assert "faCalendar" in edits.tidy_layout("\\hfill\\faCalendar\\ June 2025")


def test_a_fact_repeated_in_the_summary_is_not_misplaced():
    point = "Cut call report time from 9 s to 2 s with Redis Streams."
    doc = ("\\begin{document}\n\\section{Summary}\n" + point + "\n\\section{Projects}\nCallDesk -- Voice Agent Platform\n"
           "%s\nFindIt (RAG)\n%s\n\\end{document}")
    accepted = [sug(target="CallDesk – Voice Agent Platform | Python, FastAPI, Redis", suggestion=point)]
    assert edits.placement_problems(doc % (point, "x"), RESUME, accepted) == []
    assert "wrong place" in edits.placement_problems(doc % ("x", point), RESUME, accepted)[0]


def test_a_shorter_line_may_not_drop_facts():
    old = "Enforced Indian telecom rules on every call with a gate for consent, DLT, DNC and calling hours."
    assert style.loses_facts(old, "Added a call gate for consent, DLT, DNC and calling hours.")
    assert not style.loses_facts(old, "Enforced Indian telecom rules on every call; the gate checks consent, DLT, DNC and calling hours.")
    assert style.loses_facts("Taught discharge instructions to diabetic patients and their families, about 10 families a week.",
                             "Taught 10 families a week before discharge.")


def test_header_has_no_empty_slots_and_large_names_keep_their_height():
    body = "{\\fontsize{28}{30}\\selectfont\\textbf{A}\\\\\\textbf{B}}\\par\nKochi\\hspace{6pt}|\\hspace{6pt}LinkedIn\n\\section{Education}\\sub{B.Sc}{CGPA: }"
    out = edits.tidy_layout(edits.drop_empty_links(body, "Kochi"))
    assert "LinkedIn" not in out and "|" not in out and "CGPA" not in out and "\\par}" in out


def test_a_result_may_not_be_dropped_but_filler_may():
    assert style.loses_facts("Started SBAR sheets and cut reports from 6 to 1.", "Started SBAR sheets for the ward.")
    assert not style.loses_facts("Made every score actionable, by generating explainable ratings for skills and formatting.",
                                 "Generated explainable score ratings for skills and formatting.")


def test_columns_stay_side_by_side_and_lone_skills_lose_their_colon():
    out = edits.tidy_layout("\\sidebar{a\n}\n\n\\hfill\\vrule width 0.5pt\\hfill\n\n\\mainbody{b}\n"
                            "\\textbf{Epic EHR:} & \\textbf{SBAR:} \\\\\n\\textbf{Backend:} & Python \\\\")
    assert "\n}\\hfill\\vrule width 0.5pt\\hfill\\mainbody{b}" in out
    assert "\\textbf{Epic EHR} & \\textbf{SBAR} \\\\" in out and "\\textbf{Backend:} & Python" in out


def test_summary_does_not_borrow_the_employers_field():
    job = "Junior data analyst for our food delivery operations team. SQL and dashboards."
    source = "Analysed bus GPS data in Python. Built a Power BI dashboard for bus delays."
    out = style.drop_borrowed_field("Junior data analyst in food delivery operations. Analysed GPS data in Python.", source, job)
    assert out == "Junior data analyst. Analysed GPS data in Python."
    kept = "Data analyst with project work in bus delays, for a Power BI dashboard."
    assert style.drop_borrowed_field(kept, source, job) == kept
