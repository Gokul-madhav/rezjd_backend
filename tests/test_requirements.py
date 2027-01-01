"""Gaps, scores, questions and suggestions all follow from one checked list of requirements."""
from __future__ import annotations

import json
from datetime import date

import pytest

from app.ai import deterministic, edits, engine, prompts, requirements as req, style
from app.ai.engine import Usage
from app.services import gpt_service

RESUME = """Meena K
meena@example.com | 98400 22222
Objective
To work in a reputed company.
Experience
Accounts Assistant - Lakshmi Textiles, Coimbatore (Apr 2021 - Present)
- Responsible for purchase entries in Tally.
- GST filing.
- Helped the senior accountant during audit.
- Maintained courier register.
Accounts Trainee - RK Associates (Jun 2020 - Mar 2021)
- Entered bills for 15 clients.
Education
B.Com, 2017 - 2020
Skills
Tally Prime, MS Excel, GST
"""
JD = """Accounts Executive
- File GST returns on time.
- Support month-end closing.
Requirements
- 3+ years of accounting experience.
- Tally; SAP or Zoho Books is an advantage.
- Excel, Power BI and SQL.
"""
ITEMS = {
    "1": [{"requirement": "file GST returns", "terms": ["file GST returns", "GST filing"], "kind": "duty"}],
    "2": [{"requirement": "month-end closing", "terms": ["month-end closing"], "kind": "duty", "status": "shown"}],
    "3": [{"requirement": "3+ years of accounting experience", "terms": ["3+ years"], "kind": "experience",
           "status": "absent", "gap": "only two years"}],
    "4": [{"requirement": "Tally", "terms": ["Tally"], "kind": "tool"},
          {"requirement": "SAP", "terms": ["SAP"], "kind": "tool"},
          {"requirement": "Zoho Books", "terms": ["Zoho Books"], "kind": "tool"}],
    "5": [{"requirement": "Excel, Power BI and SQL", "terms": ["Excel", "Power BI", "SQL"], "kind": "tool"},
          {"requirement": "Kafka", "terms": ["Kafka"], "kind": "tool"}],
}


@pytest.fixture(autouse=True)
def _reset():
    prompts.invalidate_cache()
    engine.invalidate_settings()
    yield
    engine.set_transport_for_tests(None)
    prompts.invalidate_cache()
    engine.invalidate_settings()


def checked():
    return {r["name"]: r for r in req.check(ITEMS, RESUME, JD)}


def test_the_resume_decides_what_is_a_gap_not_the_model():
    rows = checked()
    assert rows["file GST returns"]["status"] == "shown"          # said in other words
    assert rows["month-end closing"]["status"] == "absent"        # the model said "shown"
    assert rows["3+ years of accounting experience"]["status"] == "shown"  # the model miscounted
    assert rows["Tally"]["status"] == "shown" and rows["Excel"]["status"] == "listed"
    assert {"Power BI", "SQL"} <= set(rows)                       # one bundled item is three requirements
    assert rows["SAP or Zoho Books"]["must"] is False and "SAP" not in rows
    assert "Kafka" not in rows                                    # the job never asks for it
    gaps = req.gaps(list(rows.values()))
    assert gaps[0] == "Power BI: not in your resume." and "(nice to have)" in gaps[-1]
    assert any(g.startswith("Month-end closing: not in your resume") for g in gaps)


def test_product_names_need_the_product():
    assert not req.mentions("Google Ads", "Ran Meta Ads and checked Google Analytics")
    assert req.mentions("vendor reconciliation", "Reconciled 40 vendor accounts")
    assert req.mentions("CI/CD", "Wrote the GitHub Actions pipeline") and not req.mentions("Go", "ready to go live")


def test_experience_is_counted_from_the_dated_jobs():
    assert 4.5 <= req.experience_years(RESUME, date(2024, 12, 1)) <= 4.6
    assert req.experience_years("Skills\nPython") is None


def test_scores_rise_with_proof_and_never_with_wording():
    rows = req.check(ITEMS, RESUME, JD)
    facts, coverage = deterministic.resume_facts(RESUME), deterministic.keyword_coverage(RESUME, JD)
    breakdown = deterministic.aggregate_scores({"language": 9}, {"industry": 5}, facts, coverage, rows, RESUME)

    def after(line, new):
        return deterministic.rescore_with_changes(breakdown, RESUME, JD, [new], [line], RESUME.replace(line, new))

    same = after("Maintained courier register.", "Kept the courier register.")
    assert same["updated_match_score"] == breakdown["match_score"] and same["newly_covered"] == []
    better = after("Maintained courier register.", "Closed the books at month-end closing with an Excel report.")
    assert better["updated_match_score"] > breakdown["match_score"] and better["updated_ats_score"] > breakdown["ats_score"]
    assert set(better["newly_covered"]) == {"month-end closing", "Excel"} and "month-end closing" not in better["still_missing"]


def test_every_gap_gets_a_question_in_order():
    gaps = req.gaps(req.check(ITEMS, RESUME, JD))
    engine.set_transport_for_tests(lambda *a: (
        '{"questions": [{"question": "Did returns get faster after you changed the filing?", "why": "w", "gap_indices": []},'
        '{"question": "Did you help close the books at month-end?", "why": "w", "gap_indices": [%d]}]}' % (
            1 + next(n for n, g in enumerate(gaps) if g.startswith("Month-end"))), Usage(1, 1, 0), "stop"))
    out = gpt_service.generate_questions(gaps, RESUME, JD)
    assert [d.gap for d in out.details[:-1]] == [req.gap_name(g) for g in gaps] and out.details[-1].gap is None
    assert out.places[0].startswith("Accounts Assistant")
    assert {"Power BI", "SQL", "Excel", "SAP or Zoho Books"} <= {d.gap for d in out.details}
    assert next(d for d in out.details if d.gap == "SAP or Zoho Books").optional


def build(*items, told=""):
    return gpt_service.build_suggestions(list(items), resume_text=RESUME, source_text=RESUME + "\n" + told, answers=told,
                                         limit=20, jd_text=JD, requirements=req.check(ITEMS, RESUME, JD))


def rewrite(original, new):
    return {"type": "rewrite", "section": "Experience", "original": original, "suggestion": new}


def test_nothing_is_taken_out_unseen():
    [item] = build({"type": "structure", "section": "x", "original": "Maintained courier register.", "suggestion": "remove"})
    assert item.validation.status == "needs_confirmation" and item.target.startswith("Accounts Assistant")
    # A line that shows something the job asks for, or names real work, is not offered for removal.
    assert build({"type": "structure", "section": "x", "original": "GST filing.", "suggestion": "remove"}) == []
    # Another fact in the place of a line is a removal in disguise.
    swapped = build(rewrite("Maintained courier register.", "Cut report time from 1 day to 2 hours in Excel."),
                    told="Report time went from 1 day to 2 hours in Excel")
    assert all(s.original is None for s in swapped)
    swapped = build(rewrite("GST filing.", "Closed the books in Excel within 3 days."), told="I closed the books in Excel within 3 days")
    assert all(s.original is None for s in swapped)
    # Nor may a few words in the middle of a line become a sentence.
    assert build(rewrite("purchase entries", "Entered purchase bills in Tally.")) == []


def test_rewrites_add_no_guessed_detail_and_keep_the_share_of_work():
    assert build(rewrite("Helped the senior accountant during audit.",
                         "Helped the senior accountant during audit by preparing supporting documents.")) == []
    [item] = build(rewrite("Helped the senior accountant during audit.", "Ran the yearly audit of the senior accountant alone."),
                   told="I ran the yearly audit alone")
    assert "role_upgraded" in [f["code"] for f in item.validation.flags]


def test_summary_does_not_repeat_the_job_post():
    jd = "Marketing Specialist\nWork with design and sales teams on launches for our consumer brand."
    source = "Marketing executive. Wrote newsletters. Helped the sales team."
    assert style.borrowed_phrases("Works with design and sales teams on launches.", source, jd)
    assert style.borrowed_phrases("Marketing executive for a consumer brand.", source, jd)
    assert not style.borrowed_phrases("Marketing executive who wrote newsletters.", source, jd)


def test_long_lines_split_without_losing_words():
    assert edits.split_line("Wrote endpoints for the mobile app, and also reviewed pull requests from two interns.") == \
        "Wrote endpoints for the mobile app.\nReviewed pull requests from two interns."
    assert edits.split_line("Built and tested the app.") is None


def test_one_fact_gives_one_line():
    job = "Accounts Assistant - Lakshmi Textiles"
    told = "I file GSTR-1 and GSTR-3B every month, no late fee in last 2 years."
    out = build({"type": "addition", "section": "Experience", "target": job,
                 "suggestion": "Filed GSTR-1 and GSTR-3B monthly with no late fees in the last two years."},
                {"type": "addition", "section": "Experience", "target": job,
                 "suggestion": "Filed GSTR-1 and GSTR-3B every month with no late fee in the last 2 years."}, told=told)
    assert [(s.type, s.original) for s in out] == [("rewrite", "GST filing.")]


WORDY = """Full Stack Engineer
Design production-ready software using AI-native practices and AI copilots, without compromising quality.
Requirements
- Backend: Java (Spring Boot) / .NET (C#)
- Docker and Kubernetes
- GraphQL, JavaScript
- Minimum 5 years of experience
"""
DEV = """Asha Rao
Skills
Languages: Python, Git
Experience
Research Intern - Lab June \u2013 July 2025
- Built a pipeline in PyTorch.
- Wrote the docs.
Projects
Voice Agent | Python, TypeScript, Docker
- Built the call screen and a hybrid encoder with an nnU-Net decoder.
- Ran five Docker services.
Education
B.Tech 2026
Certifications
Java Foundation (Infosys)
"""


def item(name, *terms, kind="tool", **more):
    return {"requirement": name, "asks": name, "terms": list(terms or [name]), "kind": kind, **more}


def test_slogans_pairs_and_choices_become_real_requirements():
    rows = {r["name"]: r for r in req.reviewed([
        item("without compromising quality", kind="duty"), item("AI-native practices", kind="skill"),
        item("AI coding tools", "Copilot", "Cursor", kind="skill", asks="AI-native practices and AI copilots"),
        item("Java with Spring Boot", "Java", "Spring Boot", asks="Java (Spring Boot)"), item(".NET", ".NET", "C#"),
        item("Docker and Kubernetes", "Docker", "Kubernetes"), item("GraphQL"), item("JavaScript"),
        item("5+ years", "5 years", kind="experience", asks="Minimum 5 years of experience"),
    ], DEV, WORDY)}
    assert not {"without compromising quality", "AI-native practices", "Docker and Kubernetes"} & set(rows)
    assert rows["Docker"]["status"] == "shown" and rows["Kubernetes"]["status"] == "absent"
    # "nnU-Net" is no .NET, and a Java certificate is no Java work.
    assert rows["Java with Spring Boot or .NET"]["status"] == "listed"
    assert rows["JavaScript"]["status"] == "shown" and rows["JavaScript"]["reword"]  # shown by TypeScript
    assert "under a year" in rows["5+ years"]["gap"]
    # Shown in a project, asked for, and missing from the Skills section.
    assert req.skill_names(rows.values(), "Languages: Python, Git", DEV) == ["Docker", "JavaScript"]


def test_a_gap_is_asked_about_any_project_also_one_not_on_the_resume():
    gaps = ["GraphQL: not in your resume.", "CI/CD: not in your resume.", "Docker: mentioned, but without any detail or result."]
    engine.set_transport_for_tests(lambda *a: (
        '{"questions": [{"about": "Voice Agent", "question": "Have you used GraphQL in any project, even one not on your resume? If yes, what did you build?", "gap_indices": [1]},'
        '{"about": "Voice Agent", "question": "Have you used CI/CD in any project, even one not on your resume? If yes, what did you build?", "gap_indices": [2]},'
        '{"about": "Voice Agent", "question": "In Voice Agent, what ran in the five Docker services?", "gap_indices": [3]}]}', Usage(1, 1, 0), "stop"))
    out = gpt_service.generate_questions(gaps, DEV, WORDY)
    assert [d.gap for d in out.details] == ["GraphQL", "CI/CD", "Docker"]
    assert [bool(d.about) for d in out.details] == [False, False, True]


def test_an_answer_about_another_project_becomes_a_new_project():
    told = "Stock App, built with React and GraphQL. I wrote the product search, it returns results in 200 ms."
    def offer(text):
        return gpt_service.build_suggestions(
            [{"type": "addition", "section": "Projects", "category": "new_project", "suggestion": text}],
            resume_text=DEV, source_text=DEV + "\n" + told, answers=told, limit=10, jd_text=WORDY)
    [new] = offer("Stock App | React, GraphQL, Kafka\nWrote the product search in GraphQL, returning results in 200 ms.")
    assert new.category == "new_project" and new.validation.status == "verified"
    assert new.suggestion.splitlines()[0] == "Stock App | React, GraphQL"  # Kafka was never said
    edited, left = edits.apply_changes(DEV, [new.model_copy(update={"status": "accepted"})])
    assert not left and [e.name for e in edits.resume_entries(edited) if e.section == "projects"] == ["Voice Agent", "Stock App"]
    assert edited.index("Stock App") < edited.index("Education") and "Ran five Docker services." in edited
    # Nothing invented, and nothing that is there already.
    assert offer("Cloud Portal | AWS\nMigrated 40 servers to AWS.") == []
    assert offer("Voice Agent | Python\nWrote the product search in GraphQL.") == []
    # A resume without projects gets the section.
    bare = DEV[:DEV.index("Projects")] + DEV[DEV.index("Education"):]
    edited, left = edits.apply_changes(bare, [new.model_copy(update={"status": "accepted"})])
    assert not left and "PROJECTS\nStock App | React, GraphQL\n" in edited


def test_an_edit_that_only_reorders_words_is_not_offered():
    line = "Entered bills for 15 clients."
    assert build(rewrite(line, "For 15 clients, entered bills.")) == []


def test_a_strong_summary_is_not_traded_for_a_weaker_one():
    strong = "AI engineer who built a voice platform in 6 languages at 1.7 s response, serving 500 users with 90% accuracy."
    resume = DEV.replace("Skills\n", f"Summary\n{strong}\nSkills\n", 1)
    def offer(text):
        return gpt_service.build_suggestions([{"type": "rewrite", "section": "Summary", "original": strong, "suggestion": text}],
                                             resume_text=resume, source_text=resume, limit=5, jd_text=WORDY)
    assert offer("Built voice platforms in 6 languages and served 500 users with 90% accuracy and 1.7 s response.") == []
    assert offer("AI engineer who builds voice platforms and other software for many users in Python and TypeScript.") == []


def test_unclear_work_is_asked_about_after_the_gaps_and_never_past_fifteen():
    gaps = [f"Tool{n}: not in your resume." for n in range(1, 13)] + ["5+ years: The job asks for 5+ years of work."]
    asked = ([{"question": f"Have you used Tool{n} in any project? If yes, what for?", "gap_indices": [n]} for n in range(1, 13)]
             + [{"question": "How many years have you worked full time?", "gap_indices": [13]}]
             + [{"about": "Voice Agent", "question": q, "gap_indices": []} for q in (
                 "In Voice Agent, who calls it and why?", "What did you write yourself in the encoder?",
                 "Which of the five services handles billing?", "How long does one call last now?")])
    engine.set_transport_for_tests(lambda *a: (json.dumps({"questions": asked}), Usage(1, 1, 0), "stop"))
    out = gpt_service.generate_questions(gaps, DEV, WORDY)
    assert len(out.details) == 15 and [bool(d.gap) for d in out.details] == [True] * 12 + [False] * 3
    assert all(d.optional for d in out.details if d.about) and not any("years" in d.question for d in out.details)


def test_no_product_is_claimed_because_a_similar_one_was_used():
    jd = "Engineer\nVector databases such as Pinecone or Weaviate.\nSQL.\nAI coding tools.\nDocker."
    resume = DEV.replace("- Ran five Docker services.", "- Stored embeddings in ChromaDB and calls in PostgreSQL.")
    rows = req.reviewed([item("Vector databases", "Pinecone", "Weaviate", "ChromaDB"), item("SQL", "SQL", "PostgreSQL"),
                         item("AI coding tools", "AI coding tools", "Cursor", "Claude Code", kind="skill"), item("Docker")], resume, jd)
    named = req.skill_names(rows, "Languages: Python, Git", resume)
    assert "Pinecone" not in named and "Pinecone" not in req.block(rows) and {"Vector databases", "PostgreSQL"} <= set(named)
    # An answer that names the tool is proof of that tool.
    assert req.told_names(rows, "I use Cursor every day", "Python") == ["Cursor"]


def test_the_heading_of_another_project_gets_no_new_tool():
    told = "I used GraphQL in my Stock App"
    assert gpt_service.build_suggestions(
        [{"type": "rewrite", "section": "Projects", "original": "Voice Agent | Python, TypeScript, Docker",
          "suggestion": "Voice Agent | Python, TypeScript, Docker, GraphQL"}],
        resume_text=DEV, source_text=DEV + "\n" + told, answers=told, limit=5, jd_text=WORDY) == []


def test_what_one_project_shows_is_not_written_into_another():
    jd = "Engineer\nLLM evaluation.\nDocker.\nPython."
    resume = ("Asha Rao\nProjects\nVoice Agent | Python\n- Scored calls with LLM evaluation on 200 samples.\n- Ran five Docker services.\n"
              "Resume Checker | React\n- Raised match accuracy by 25% by adding semantic similarity.\n- Built the upload page.\nSkills\nPython")
    rows = req.reviewed([item("LLM evaluation", kind="skill"), item("Docker"), item("Python")], resume, jd)
    line = "Raised match accuracy by 25% by adding semantic similarity."
    def offer(where="", told=""):
        return gpt_service.build_suggestions(
            [{"type": "rewrite", "section": "Projects", "original": line, "suggestion": "Raised match accuracy by 25% with semantic similarity and LLM evaluation."}],
            resume_text=resume, source_text=resume + "\n" + told, answers=told, limit=5, jd_text=jd, requirements=rows,
            placed=[(where, told)] if told else [])
    assert offer() == []
    assert offer("[Voice Agent | Python] LLM evaluation?", "LLM evaluation on 200 calls") == []
    assert offer("[New project] LLM evaluation?", "LLM evaluation in my Quiz App") == []
    assert len(offer("[Resume Checker | React] LLM evaluation?", "LLM evaluation of each match result")) == 1


def test_a_product_that_runs_on_a_model_shows_llm_work():
    jd = "Engineer\nLLM APIs.\nLLM applications.\nDocker."
    asked = [item("LLM APIs", kind="skill"), item("LLM applications", kind="skill"), item("Docker")]
    def status(line):
        return [r["status"] for r in req.reviewed(asked, DEV.replace("- Ran five Docker services.", line), jd)[:2]]
    assert status("- Built a phone agent with Plivo and Claude.") == ["shown", "shown"]
    assert status("- Wrote tests with Claude Code.") == ["absent", "absent"]


def test_a_family_of_tools_is_shown_by_one_of_them_and_a_degree_subject_is_no_gap():
    jd = "Engineer\nVector databases.\nPrompt engineering.\nComputer Science degree.\nDocker."
    asked = [item("Vector databases", "Pinecone", "Weaviate"), item("Prompt engineering", kind="skill"),
             item("Computer Science", kind="knowledge"), item("Docker")]
    resume = DEV.replace("- Ran five Docker services.", "- Stored memories in ChromaDB.\n- Wrote system prompts for six languages.")
    found = {r["name"]: r["status"] for r in req.reviewed(asked, resume, jd)}
    assert found["Vector databases"] == found["Prompt engineering"] == "shown" and "Computer Science" not in found
    assert {r["status"] for r in req.reviewed(asked, DEV, jd) if r["name"] != "Docker"} == {"absent"}
