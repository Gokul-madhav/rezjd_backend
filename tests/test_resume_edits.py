"""Questions, suggestions and placement: the faults users reported, pinned down."""
from __future__ import annotations

import asyncio
import io

import pytest
from docx import Document
from sqlalchemy import select

from app.ai import deterministic, edits, engine, prompts, style
from app.ai.engine import Usage
from app.ai.workflows import BUILTIN_LABEL, WORKFLOWS
from app.db.ai_models import AIPromptVersion
from app.models import QAPair, Suggestion
from app.services import gpt_service, latex_compiler, page_fit
from app.services.extractor import extract_text_from_docx
from app.services.latex_validator import validate_latex

RESUME = """ASHA RAO
asha@example.com | +91 90000 00000 | github.com/asha-rao
SUMMARY
Backend engineer working on voice and search products.
TECHNICAL SKILLS
Languages: Python, TypeScript
Backend & Infra: FastAPI, Redis, Docker
EXPERIENCE
Research Intern – City Institute | Face Reconstruction June 2025
• Rebuilt 3D meshes for 300+ faces with a PyTorch pipeline.
• Cut alignment error by 20% with outlier rejection, measured on the
Baseline Set of faces used by the lab.
PROJECTS
CallDesk – Voice Agent Platform | Python, FastAPI, Redis
• Built a voice agent platform that answers calls in 6 languages.
• Worked on call reports.
FindIt (RAG) | Python, LangChain
• Built document search over 2,000 files.
PUBLICATIONS
• Court Judgment Classification with Longformer, IEEE Xplore, 90% accuracy on 6 classes.
EDUCATION
B.Tech, Computer Science, City Institute 2026
"""
JD = "Backend engineer. Requirements: Python, Kafka, Kubernetes, CI/CD, Grafana, message queues."


def sug(**kw) -> Suggestion:
    base = dict(id="s", section="Projects", type="addition", suggestion="x", status="accepted")
    return Suggestion(**{**base, **kw})


@pytest.fixture(autouse=True)
def _reset():
    prompts.invalidate_cache()
    engine.invalidate_settings()
    yield
    engine.set_transport_for_tests(None)
    prompts.invalidate_cache()
    engine.invalidate_settings()


def answer_with(*responses):
    """Fake model that returns each response in turn and records the prompts."""
    import json

    seen, queue = [], list(responses)

    def transport(model, system, user, params):
        seen.append(user)
        out = queue.pop(0) if len(queue) > 1 else queue[0]
        return out if isinstance(out, str) else json.dumps(out), Usage(1, 1, 0), "stop"

    engine.set_transport_for_tests(transport)
    return seen


# --- placement ---------------------------------------------------------------
def test_entries_ignore_wrapped_bullets_and_other_sections():
    assert [(e.section, e.name) for e in edits.resume_entries(RESUME)] == [
        ("experience", "Research Intern – City Institute"),
        ("projects", "CallDesk – Voice Agent Platform"),
        ("projects", "FindIt (RAG)"),
    ]


def test_addition_goes_under_its_own_project():
    text, left = edits.apply_changes(RESUME, [
        sug(target="CallDesk", suggestion="Set up GitHub Actions to run the tests on every push."),
        sug(target="FindIt (RAG)", suggestion="Reranked the top 20 results with a cross-encoder."),
    ])
    lines = text.splitlines()
    assert left == []
    assert lines[lines.index("• Worked on call reports.") + 1] == "• Set up GitHub Actions to run the tests on every push."
    assert lines[lines.index("PUBLICATIONS") - 1] == "• Reranked the top 20 results with a cross-encoder."


def test_rewrite_is_applied_across_a_line_break_and_skills_join_their_category():
    text, left = edits.apply_changes(RESUME, [
        sug(type="rewrite", section="Experience", suggestion="Cut alignment error by 20%.",
            original="Cut alignment error by 20% with outlier rejection, measured on the Baseline Set of faces used by the lab."),
        sug(section="Skills", target="Backend", suggestion="Grafana, Redis"),
    ])
    assert "• Cut alignment error by 20%.\nPROJECTS" in text and left == []
    assert "Backend & Infra: FastAPI, Redis, Docker, Grafana\n" in text


def test_unknown_target_is_left_to_the_user_not_guessed():
    item = sug(target="Something else", suggestion="Did a thing with a tool.")
    text, left = edits.apply_changes(RESUME, [item])
    assert text == RESUME and left == [item]


LATEX = r"""\begin{document}
\href{https://github.com/asha-rao}{github.com/asha-rao}
\section{Summary} Backend engineer working on voice and search products.
\section{Skills} Languages: Python, TypeScript \\ Backend \& Infra: FastAPI, Redis, Docker
\section{Experience}
\resumeSubheading{Research Intern}{June 2025}{City Institute}{}
\resumeItem{Rebuilt 3D meshes for 300+ faces with a PyTorch pipeline.}
\resumeItem{Cut alignment error by 20\% with outlier rejection, measured on the Baseline Set of faces used by the lab.}
%s
\section{Projects}
\resumeProjectHeading{CallDesk -- Voice Agent Platform}{Python, FastAPI, Redis}
\resumeItem{Built a voice agent platform that answers calls in 6 languages.}
\resumeItem{Worked on call reports.}
%s
\resumeProjectHeading{FindIt (RAG)}{Python, LangChain}
\resumeItem{Built document search over 2,000 files.}
%s
\section{Education} B.Tech, Computer Science, City Institute 2026
\end{document}"""
POINT = "Set up GitHub Actions to run the tests on every push."
PAPER = r"\section{Publications} Court Judgment Classification with Longformer, IEEE Xplore, 90\% accuracy on 6 classes."


def fill(a="", b="", c=""):
    head, x, y, z = LATEX.split("%s")
    return head + a + x + b + y + c + z


def test_misplaced_and_missing_points_are_found():
    accepted = [sug(target="CallDesk", suggestion=POINT)]
    item = rf"\resumeItem{{{POINT}}}"
    assert edits.placement_problems(fill(b=item), RESUME, accepted) == []
    assert "belongs under" in edits.placement_problems(fill(a=item), RESUME, accepted)[0]
    assert "missing" in edits.placement_problems(fill(), RESUME, accepted)[0]


def test_dropped_sections_and_links_are_found():
    assert edits.missing_content(fill(c=PAPER), RESUME) == []
    problems = edits.missing_content(fill().replace("github.com/asha-rao", "GitHub"), RESUME)
    assert any("Longformer" in p for p in problems) and "contact link github.com/asha-rao" in problems


def test_generation_sends_placed_edits_and_retries_a_bad_draft():
    item = rf"\resumeItem{{{POINT}}}"
    seen = answer_with(fill(a=item), fill(b=item, c=PAPER))
    latex = gpt_service.generate_latex_resume(RESUME, [sug(target="CallDesk", suggestion=POINT)], "professional", 1)
    assert f"• Worked on call reports.\n• {POINT}\nFindIt (RAG)" in seen[0]
    assert "fix the position" in seen[1] and "left out this real content" in seen[1]
    assert latex.index("CallDesk") < latex.index(POINT) < latex.index("FindIt") and "Longformer" in latex


# --- suggestions -------------------------------------------------------------
def item(**kw):
    return {"type": "addition", "section": "Experience", "target": None, "original": None, "suggestion": "",
            "reason": "r", "jd_keywords": [], "impact": "high", **kw}


def test_every_answer_is_used_and_denials_never_are():
    qa = [
        QAPair(question="How do events move in CallDesk?",
               answer="No Kafka. In CallDesk I used Redis Streams to pass call events to the report worker."),
        QAPair(question="How is FindIt ranked?", answer="I rerank the top 20 results with a cross-encoder model."),
        QAPair(question="Kubernetes?", answer="No, I have not used Kubernetes."),
    ]
    first = {"suggestions": [
        item(target="CallDesk", suggestion="Used Redis Streams to pass call events to the report worker."),
        item(section="Summary", suggestion="Note: while I have not used Kubernetes, I know Docker."),
        item(target="CallDesk", suggestion="Ran the call services on Kubernetes."),
    ]}
    second = {"changes": [
        {"line": None, "new": "• Reranked the top 20 results with a cross-encoder model.",
         "section": "Projects", "target": "FindIt (RAG)", "reason": "r"},
    ]}
    seen = answer_with(first, second)
    result = gpt_service.generate_suggestions(RESUME, JD, qa)
    by_text = {s.suggestion: s for s in result.suggestions}
    assert len(seen) == 2
    assert "answer not used yet: How is FindIt ranked?" in seen[1] and "answer not used yet: How do events" not in seen[1]
    redis = by_text["Used Redis Streams to pass call events to the report worker."]
    # Filed under Experience by the model; the heading decides.
    assert redis.section == "Projects" and redis.target.startswith("CallDesk") and redis.validation.status == "verified"
    assert by_text["Reranked the top 20 results with a cross-encoder model."].target.startswith("FindIt")
    assert not any("have not" in text for text in by_text)
    # Denied tools are not evidence.
    assert not any("Kubernetes" in text for text in by_text)
    assert result.targets[1].startswith("CallDesk")


def test_unplaced_addition_is_flagged():
    [only] = gpt_service.build_suggestions([item(suggestion="Wrote the billing service in Python.")],
                                           resume_text=RESUME, limit=5,
                                           source_text=RESUME + "\nI wrote the billing service.")
    assert only.target is None and only.validation.flags[-1]["code"] == "placement_unclear"


@pytest.mark.parametrize("original,new,shown", [
    ("Rebuilt 3D meshes for 300+ faces with a PyTorch pipeline.",
     "Developed a PyTorch pipeline to rebuild 3D meshes for 300+ faces.", False),          # synonym swap
    ("Cut alignment error by 20% with outlier rejection", "Cut alignment error with outlier rejection", False),
    ("Worked on call reports.", "Built the call reports.", True),                           # vague opener
])
def test_rewrites_must_improve_something(original, new, shown):
    out = gpt_service.build_suggestions([item(type="rewrite", original=original, suggestion=new)],
                                        resume_text=RESUME, source_text=RESUME, limit=5, jd_text=JD)
    assert bool(out) is shown


def test_stock_wording_is_removed_but_the_users_own_words_stay():
    assert style.polish("Leveraged Redis — a robust queue — to pass events, showcasing backend skills.") \
        == "Used Redis, a queue, to pass events."
    assert style.polish("Deployed on EC2, ensuring seamless scalability.") == "Deployed on EC2."
    assert style.polish("Built a robust parser.", source="I wrote a robust parser") == "Built a robust parser."
    assert "2019–2021" in style.polish("Ran the lab 2019–2021.")


def test_false_gap_is_dropped():
    gaps = ["No mention of Redis", "No mention of Kubernetes", "FindIt uses RAG, but reranking is not described"]
    assert deterministic.drop_false_gaps(gaps, RESUME) == gaps[1:]


def test_questions_see_the_whole_resume_and_job():
    seen = answer_with({"questions": [{"about": "FindIt", "question": "How big are the chunks?", "why": "RAG"}]})
    out = gpt_service.generate_questions(["gap"], RESUME + "x " * 2000 + "RESUME-END", JD + " y" * 2000 + "JD-END")
    assert "RESUME-END" in seen[0] and "JD-END" in seen[0]
    assert out.details[0].about.startswith("FindIt")


# --- prompt registry ---------------------------------------------------------
def test_new_builtin_prompt_replaces_an_untouched_seed_only(db_session):
    prompts.sync_registry(db_session)
    for version in db_session.scalars(select(AIPromptVersion)):
        version.change_note, version.system_prompt = "Seeded from builtin-2.", "OLD"
    db_session.commit()
    admin = prompts.create_draft(
        db_session, "resume_roast", system_prompt="ADMIN Return JSON",
        user_prompt_template=WORKFLOWS["resume_roast"].user_prompt_template,
        model_config=None, output_schema=None, change_note="mine", admin_uid="a", admin_email=None)
    prompts.activate_version(db_session, admin, admin_uid="a", admin_email=None)
    prompts.invalidate_cache()
    # Used right away, even before the registry is synced.
    assert prompts.get_active_prompt("resume_suggestions", db_session).label == BUILTIN_LABEL
    assert prompts.get_active_prompt("resume_roast", db_session).system_prompt == "ADMIN Return JSON"

    assert prompts.sync_registry(db_session)["versions"] == len(WORKFLOWS) - 1
    assert prompts.sync_registry(db_session)["versions"] == 0
    active = prompts.get_active_prompt("resume_suggestions", db_session)
    assert active.label == "v2" and active.system_prompt == WORKFLOWS["resume_suggestions"].system_prompt
    # An administrator may still go back to the old one.
    prompts.rollback_assignment(db_session, "resume_suggestions", admin_uid="a", admin_email=None)
    assert prompts.get_active_prompt("resume_suggestions", db_session).system_prompt == "OLD"


# --- documents ---------------------------------------------------------------
def test_docx_tables_and_header_are_read():
    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "asha@example.com"
    doc.add_paragraph("Asha Rao")
    row = doc.add_table(rows=1, cols=2).rows[0]
    row.cells[0].text, row.cells[1].text = "Skills", "Python, Redis"
    doc.add_paragraph("Education")
    buffer = io.BytesIO()
    doc.save(buffer)
    assert extract_text_from_docx(buffer.getvalue()).splitlines() == [
        "asha@example.com", "Asha Rao", "Skills | Python, Redis", "Education"]


def test_validator_accepts_tables_and_still_catches_mistakes():
    def doc(body):
        return "\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}"

    assert validate_latex(doc("\\begin{tabular}{ll}\nPython & Django \\\\\n\\end{tabular}\nsmall~gap \\{x")).valid
    assert not validate_latex(doc("Tom & Jerry")).valid
    assert not validate_latex(doc("Grew 25% in a year")).valid
    assert not validate_latex(doc("\\textbf{open")).valid


def compiled_with(monkeypatch, *layouts):
    sources, queue = [], list(layouts)

    async def compiled(source, repair):
        sources.append(source)
        return latex_compiler.CompileResult(success=True, pdf_bytes=str(len(sources)).encode(), attempts=1)

    monkeypatch.setattr(latex_compiler, "_compile_pipeline", compiled)
    monkeypatch.setattr(latex_compiler.page_fit, "measure", lambda pdf: queue.pop(0))
    return sources


def test_one_page_resume_is_scaled_until_it_fits(monkeypatch):
    Layout = page_fit.Layout
    body = "\\documentclass{article}\n%s\n\\begin{document}\nHello\\newpage there\n\\end{document}"
    source = body % latex_compiler.ONE_PAGE_MARK
    sources = compiled_with(monkeypatch, Layout(pages=2), Layout(pages=1, body_pt=8))
    assert asyncio.run(latex_compiler.compile_latex(source, None)).pdf_bytes == b"2"
    assert "rzfit" in sources[1] and "Hello there" in sources[1] and validate_latex(sources[1]).valid

    sources = compiled_with(monkeypatch, Layout(pages=1))
    asyncio.run(latex_compiler.compile_latex(source, None))
    assert len(sources) == 1  # it already fits
    sources = compiled_with(monkeypatch, Layout(pages=2))
    asyncio.run(latex_compiler.compile_latex(body % "", None))
    assert len(sources) == 1  # two pages are fine here
    compiled_with(monkeypatch, Layout(pages=2, cut_off=True), Layout(pages=1))
    assert asyncio.run(latex_compiler.compile_latex(body % "", None)).pdf_bytes == b"2"  # lost text is rescued
    compiled_with(monkeypatch, Layout(pages=2), Layout(pages=2))
    assert asyncio.run(latex_compiler.compile_latex(source, None)).pdf_bytes == b"1"


def test_layout_and_reformatted_content_raise_no_false_alarm():
    from app.ai.fact_check import unsupported_resume_content

    def doc(body):
        return "\\begin{document}\n" + body + "\n\\end{document}"

    assert unsupported_resume_content(doc("\\begin{itemize}[leftmargin=20pt,itemsep=2pt,topsep=2pt]"), RESUME) == []
    assert unsupported_resume_content(doc("Research Intern 06/2025"), RESUME) == []
    assert unsupported_resume_content(doc("Research Intern 08/2025"), RESUME)      # a month the resume never names
    resume = RESUME + "CERTIFICATIONS\nMachine Learning (Coursera) | Python Essentials (Cisco) | Java Foundation (Infosys)\n"
    split = fill(c=PAPER).replace("\\end{document}", "Machine Learning (Coursera)\\par\n\\vspace{3pt}\n"
                                  "Python Essentials (Cisco)\\par\n\\vspace{3pt}\nJava Foundation (Infosys)\n\\end{document}")
    assert edits.missing_content(split, resume) == []
    assert any("Coursera" in p for p in edits.missing_content(fill(c=PAPER), resume))


def test_separator_bars_do_not_print_as_long_dashes():
    from app.ai.fact_check import unsupported_resume_content

    out = edits.printable_bars("Engineer | Pune \\;|\\; India $|$ x\n\\begin{tabular}{l | l}")
    assert out == "Engineer \\textbar{} Pune \\;\\textbar{}\\; India $|$ x\n\\begin{tabular}{l | l}"
    assert validate_latex("\\documentclass{article}\n\\begin{document}\nA \\textbar{} B\n\\end{document}").valid
    assert unsupported_resume_content("\\begin{document}\nPython \\textbar{} Redis\n\\end{document}", RESUME) == []
