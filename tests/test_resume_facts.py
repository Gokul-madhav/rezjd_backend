"""Facts lost while typesetting go back in; questions ask for something useful."""
import json

import pytest

from app.ai import engine, facts, prompts, style
from app.ai.engine import Usage
from app.services import gpt_service

RESUME = """Asha Rao
asha@example.com | +91 90000 00000
Projects
Shop App | Python, FastAPI
- Built the order API in FastAPI and cut checkout errors by 30% for 2,000 users.
- Set up nightly backups.
Education
B.Tech, CSE - City College | CGPA 8.4 May 2026
Diploma, CSE - Town Polytechnic | 86% June 2023
"""
DOC = r"""\begin{document}
Asha Rao \href{mailto:asha@example.com}{asha@example.com} +91-90000-00000
\section{Projects}
\textbf{Shop App} Python, FastAPI
\begin{itemize}
\item Built the order API in FastAPI and cut checkout errors by 30\% for 2,000 users.
\item Set up nightly backups.
\end{itemize}
\section{Education}
\textbf{B.Tech, CSE}, City College \hfill May 2026, CGPA 8.4
\textbf{Diploma, CSE}, Town Polytechnic \hfill June 2023, 86\%
\end{document}"""


@pytest.fixture(autouse=True)
def _isolated():
    prompts.invalidate_cache()
    yield
    engine.set_transport_for_tests(None)


def test_complete_document_is_left_alone():
    assert facts.lost_facts(DOC, RESUME) == []
    assert facts.restore(DOC, RESUME) == DOC


@pytest.mark.parametrize("gone, back", [
    (", 86\\%", "June 2023, 86\\%"),
    (", CGPA 8.4", "May 2026, CGPA 8.4"),
    (" and cut checkout errors by 30\\% for 2,000 users", "cut checkout errors by 30\\% for 2,000 users"),
    ("\\item Set up nightly backups.\n", "\\item Set up nightly backups."),
])
def test_lost_fact_is_found_and_put_back(gone, back):
    broken = DOC.replace(gone, "")
    assert broken != DOC and facts.lost_facts(broken, RESUME)
    fixed = facts.restore(broken, RESUME)
    assert back in fixed and facts.lost_facts(fixed, RESUME) == []


def test_lost_contact_detail_is_reported():
    assert "asha@example.com" in facts.lost_facts(DOC.replace("asha@example.com", "x"), RESUME)[0]


def test_generation_restores_a_dropped_grade_without_a_second_call():
    calls = []

    def model(name, system, user, params):
        calls.append(name)
        return DOC.replace(", 86\\%", ""), Usage(input_tokens=1, output_tokens=1), "stop"

    engine.set_transport_for_tests(model)
    out = gpt_service.generate_latex_resume(RESUME, [], "professional", 1)
    assert "June 2023, 86\\%" in out and len(calls) == 1


def test_weak_and_repeated_questions_are_dropped():
    good = ["In Shop App, what changed after the order API went live: errors, speed or sales?",
            "Have you used Go anywhere, even in a small project? If yes, what did it do?",
            "How many customers used Shop App in a normal week?"]
    bad = ["Can you describe your experience with APIs?",
           "In Shop App, how many endpoints did you write?",
           "Have you used AWS, GCP, Azure, Kubernetes, Kafka, or Grafana anywhere?",
           "After the order API went live in Shop App, what changed: errors, speed or sales?",
           "In Shop App, how did the 45% drop in returns happen?"]
    engine.set_transport_for_tests(lambda *a: (json.dumps(
        {"questions": [{"question": q, "why": "w"} for q in good[:1] + bad + good[1:]]}), Usage(input_tokens=1, output_tokens=1), "stop"))
    out = gpt_service.generate_questions(["No Go experience"], RESUME, "Backend job")
    assert out.questions == good
    assert out.details[0].about.startswith("Shop App") and out.details[1].about is None


def test_question_notes_are_removed():
    assert style.plain_question("Have you done SEO? (optional)") == "Have you done SEO?"
    assert "—" not in style.plain_question("What improved—traffic or leads?")
