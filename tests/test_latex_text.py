"""Reading a generated resume back as plain text."""
import pytest

from app.services.extractor import REZJD_WATERMARK
from app.services.latex_text import latex_to_text
from tests.test_phase1 import _generate, career_client, career_engine, generated  # noqa: F401


def doc(body: str) -> str:
    return "\\documentclass{article}\\newcommand{\\x}[1]{SECRET #1}\n\\begin{document}\n" + body + "\n\\end{document}"


PROFESSIONAL = doc(r"""
\begin{center}{\Large \textbf{Ada Lovelace}}\\[3pt]\small Kochi \;$\cdot$\; +91 90000 00000 \;$\cdot$\; \href{mailto:ada@example.com}{ada@example.com} \;$\cdot$\; \href{https://linkedin.com/in/ada}{LinkedIn}\end{center}\vspace{-8pt}
\section{Summary}\vspace{2pt}\small{Engineer who cut costs by 40\% at R\&D. % a comment
}\vspace{2pt}
\section{Skills}\begin{tabular*}{\textwidth}{@{}l@{\hspace{2em}}l@{}}\small\textbf{Languages} & \small Python, C\#\\[2pt]\end{tabular*}
\section{Experience}\resumeSubHeadingListStart
\resumeSubheading{Engineer}{2020 -- Present}{Acme}{Remote}
\resumeItemListStart
\resumeItem{Built \textbf{APIs} for 3 teams}
\resumeItemListEnd\resumeSubHeadingListEnd
\mbox{""" + REZJD_WATERMARK + "}")


def test_professional_template_reads_like_a_resume():
    assert latex_to_text(PROFESSIONAL).split("\n") == [
        "Ada Lovelace",
        "Kochi · +91 90000 00000 · ada@example.com · LinkedIn (https://linkedin.com/in/ada)",
        "", "SUMMARY", "Engineer who cut costs by 40% at R&D.",
        "", "SKILLS", "", "Languages | Python, C#",
        "", "EXPERIENCE", "", "Engineer | 2020 – Present | Acme | Remote", "",
        "- Built APIs for 3 teams",
    ]


@pytest.mark.parametrize("body,expected", [
    (r"\company{Acme}{Kochi}\par\role{Dev}{2021 -- 2022}\begin{itemize}[leftmargin=15pt]\item Did it\end{itemize}",
     ["Acme | Kochi", "Dev | 2021 – 2022", "- Did it"]),
    (r"\begin{tabularx}{\linewidth}{L r}\\\textbf{\Large ADA} & {\raisebox{0.0\height}{\footnotesize \faPhone}\ 123}\\\end{tabularx}"
     r"\small{\item{\textbf{Tools}{: Git, SQL}\\}}", ["ADA | 123", "- Tools: Git, SQL"]),
    (r"\colorbox{headerbg}{\parbox{\dimexpr\textwidth-2\fboxsep}{{\fontsize{18}{20}\selectfont\bfseries\color{accent} ADA}\par Kochi\hspace{6pt}|\hspace{6pt}123}}",
     ["ADA", "Kochi | 123"]),
    (r"\begin{minipage}[t]{0.58\textwidth}\roleblock{Dev}{Acme}{2021}{Kochi}\end{minipage}\hfill\faMapMarker*\ India",
     ["Dev | Acme | 2021 | Kochi", "India"]),
    (r"\sidebar{\sechead{Skills}\skillbar{Python}{0.90}}\hfill\vrule width 0.5pt\hfill\mainbody{\jobentry{Dev, Acme}{Kochi}{2021}}",
     ["SKILLS", "Python", "Dev, Acme | Kochi | 2021"]),
    (r"\seniorjob{Lead}{Acme}{Core}{2019}\skill{Cloud}{AWS, GCP} Jos\'e \'{E}cole \c{c}a Zo\"e",
     ["Lead | Acme | Core | 2019", "Cloud | AWS, GCP", "José École ça Zoë"]),
    (r"\textbf{\color{navy}Alpha} \hfill Beta", ["Alpha | Beta"]),
])
def test_every_template_style_keeps_its_words(body, expected):
    assert [line for line in latex_to_text(doc(body)).split("\n") if line] == expected


def test_broken_or_hostile_input_never_fails():
    for source in ("", None, "\\begin{document}", doc("{" * 50 + "a"), doc("\\textbf"), doc("a\\"),
                   doc("\\href"), doc("\\foo{a}" * 3 + "\\item[")):
        assert isinstance(latex_to_text(source), str)
    assert latex_to_text(doc(r"\section{" * 5000 + "x" + "}" * 5000)) == ""


def test_latest_resume_text_is_the_newest_and_only_your_own(career_client, auth_as, generated, monkeypatch):  # noqa: F811
    import app.routers.resume as resume_router
    url = "/api/v1/resumes/latest/text"
    assert career_client.get(url).status_code == 404
    _generate(career_client)
    monkeypatch.setattr(resume_router, "generate_latex_resume", lambda *a, **k: PROFESSIONAL)
    _generate(career_client, resume_title="Newest", target_company="Initech")
    body = career_client.get(url).json()
    assert (body["title"], body["target_company"], body["version_number"]) == ("Newest", "Initech", 1)
    assert body["text"].startswith("Ada Lovelace") and "\\" not in body["text"]
    auth_as(uid="someone-else", email="other@example.com")
    assert career_client.get(url).status_code == 404
