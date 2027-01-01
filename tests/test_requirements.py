"""Gaps, scores, questions and suggestions all follow from one checked list of requirements."""
from __future__ import annotations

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
    assert gaps[0].startswith("Month-end closing: not in your resume") and "(nice to have)" in gaps[-1]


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
        '{"question": "Did you help close the books at month-end?", "why": "w", "gap_indices": [1]}]}', Usage(1, 1, 0), "stop"))
    out = gpt_service.generate_questions(gaps, RESUME, JD)
    assert out.details[0].gap == "Month-end closing" and out.details[-1].gap is None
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
