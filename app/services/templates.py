"""
10 ATS-friendly LaTeX resume templates.
Each template has:
  - id         : used by frontend and API
  - label      : display name
  - pages      : "1" or "2" or "1-2"
  - preamble   : verbatim LaTeX preamble (no \begin{document})
  - instructions: GPT prompt describing how to use the preamble's commands
"""
from typing import Dict


# ============================================================
# TEMPLATE 1 — Professional (MNC standard, Jake's style, 10pt)
# ============================================================
T1_PREAMBLE = r"""\documentclass[letterpaper,10pt]{article}
\usepackage{latexsym}
\usepackage[empty]{fullpage}
\usepackage{titlesec}
\usepackage[usenames,dvipsnames]{color}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{fancyhdr}
\usepackage[english]{babel}
\usepackage{tabularx}
\usepackage{microtype}
\pagestyle{fancy}\fancyhf{}\fancyfoot{}
\renewcommand{\headrulewidth}{0pt}\renewcommand{\footrulewidth}{0pt}
\addtolength{\oddsidemargin}{-0.5in}\addtolength{\evensidemargin}{-0.5in}
\addtolength{\textwidth}{1.0in}\addtolength{\topmargin}{-0.65in}\addtolength{\textheight}{1.3in}
\urlstyle{same}\raggedbottom\raggedright\setlength{\tabcolsep}{0in}
\titleformat{\section}{\vspace{-4pt}\scshape\raggedright\normalsize\bfseries}{}{0em}{}[\color{black}\titlerule\vspace{-3pt}]
\newcommand{\resumeItem}[1]{\item\small{#1}\vspace{-1.5pt}}
\newcommand{\resumeSubheading}[4]{\vspace{-1pt}\item\begin{tabular*}{0.97\textwidth}[t]{l@{\extracolsep{\fill}}r}\textbf{\small#1}&\small#2\\\textit{\small#3}&\textit{\small#4}\\\end{tabular*}\vspace{-5pt}}
\newcommand{\resumeProjectHeading}[2]{\item\begin{tabular*}{0.97\textwidth}{l@{\extracolsep{\fill}}r}\textbf{\small#1}\textit{\small$|$#2}\\\end{tabular*}\vspace{-5pt}}
\newcommand{\resumeSubHeadingListStart}{\begin{itemize}[leftmargin=0.1in,label={}]}
\newcommand{\resumeSubHeadingListEnd}{\end{itemize}\vspace{-2pt}}
\newcommand{\resumeItemListStart}{\begin{itemize}[leftmargin=0.18in,itemsep=0pt,topsep=1pt]}
\newcommand{\resumeItemListEnd}{\end{itemize}\vspace{-2pt}}"""

T1_INSTRUCTIONS = r"""Use the preamble EXACTLY as given. Then write \begin{document}...\end{document}.
HEADER: \begin{center}{\Large\textbf{NAME}}\\[3pt]\small City \;$\cdot$\; Phone \;$\cdot$\; \href{mailto:e}{email} \;$\cdot$\; \href{url}{LinkedIn}\end{center}\vspace{-8pt}
SECTIONS: \section{Title} then use \resumeSubHeadingListStart / \resumeSubHeadingListEnd for all items.
EXPERIENCE/EDUCATION: \resumeSubheading{Title}{Date}{Subtitle}{Location} then \resumeItemListStart \resumeItem{...} \resumeItemListEnd
PROJECTS: \resumeProjectHeading{Name}{Tech} then \resumeItemListStart \resumeItem{...} \resumeItemListEnd
SKILLS: tabular* with \textbf{Category} & items rows.
Section order: Summary, Skills, Experience, Projects, Education, Certifications, Achievements. Omit empty sections."""


# ============================================================
# TEMPLATE 2 — Executive (serif, conservative, 1-2 pages)
# ============================================================
T2_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=0.75in]{geometry}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{parskip}
\setlength{\parskip}{0pt}
\titleformat{\section}{\large\bfseries}{}{0em}{}[\titlerule]
\titlespacing{\section}{0pt}{10pt}{4pt}
\newcommand{\entry}[4]{{\textbf{#1}\hfill\textit{#2}}\\{\textit{#3}\hfill\textit{#4}}\vspace{2pt}}"""

T2_INSTRUCTIONS = r"""HEADER: center-aligned: {\Large\textbf{NAME}}, then contact line with | separators.
SECTIONS: \section{Title} for each section.
EXPERIENCE/EDUCATION: use \entry{Title}{Date}{Org/Degree}{Location} then a tight \begin{itemize}[leftmargin=*,noitemsep,topsep=2pt] with \item bullets.
SKILLS: comma-separated lines grouped by \textbf{Category:} prefix.
Conservative section order: Summary, Experience, Education, Skills, Certifications."""


# ============================================================
# TEMPLATE 3 — Tech Minimal (clean, single accent line, 1 page)
# ============================================================
T3_PREAMBLE = r"""\documentclass[letterpaper,10.5pt]{article}
\usepackage[margin=0.6in]{geometry}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{titlesec}
\usepackage{xcolor}
\definecolor{accent}{RGB}{37,99,235}
\titleformat{\section}{\normalsize\bfseries\color{accent}}{}{0em}{}[\color{accent}\titlerule]
\titlespacing{\section}{0pt}{8pt}{3pt}
\setlength{\parindent}{0pt}
\newcommand{\job}[3]{{\textbf{#1} $\bullet$ #2 \hfill \textit{#3}}}
\newcommand{\edu}[3]{{\textbf{#1} \hfill \textit{#2}}\\{#3}}"""

T3_INSTRUCTIONS = r"""HEADER: left-aligned: {\LARGE\textbf{NAME}} then a thin rule then single-line contact with \textbar{} separators and \href links.
SECTIONS: \section{Title}
EXPERIENCE: \job{Title}{Company}{Dates} then tight \begin{itemize}[noitemsep,topsep=2pt,leftmargin=*] bullets.
EDUCATION: \edu{Degree}{Dates}{Institution | CGPA}
SKILLS: inline comma-separated per category, bold category label.
Keep tight spacing — aim for 1 page."""


# ============================================================
# TEMPLATE 4 — Compact Two-Column (sidebar skills, 1 page)
# ============================================================
T4_PREAMBLE = r"""\documentclass[letterpaper,10pt]{article}
\usepackage[margin=0.5in]{geometry}
\usepackage{multicol}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{titlesec}
\usepackage{xcolor}
\usepackage{array}
\definecolor{hdr}{RGB}{15,23,42}
\titleformat{\section}{\normalsize\bfseries\color{hdr}\uppercase}{}{0em}{}[\color{hdr}\titlerule]
\titlespacing{\section}{0pt}{7pt}{3pt}
\setlength{\parindent}{0pt}
\setlength{\columnsep}{0.3in}"""

T4_INSTRUCTIONS = r"""HEADER: center name {\Large\textbf{NAME}} then contact row.
LAYOUT: Use a \begin{minipage}{0.32\textwidth} for LEFT COLUMN containing Skills and Education sections, and \begin{minipage}{0.64\textwidth} for RIGHT COLUMN containing Summary, Experience, Projects. Place them side by side with \hfill between.
SECTIONS inside each column: \section{Title} with tight lists.
EXPERIENCE: bold title, italic company+date, then \begin{itemize}[noitemsep,topsep=0pt,leftmargin=*] bullets.
Keep everything on 1 page with 10pt font."""


# ============================================================
# TEMPLATE 5 — Modern Colored Header (indigo banner, 1-2 pages)
# ============================================================
T5_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[top=0in,bottom=0.7in,left=0.6in,right=0.6in]{geometry}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{titlesec}
\definecolor{bannercolor}{RGB}{79,70,229}
\definecolor{accentcolor}{RGB}{79,70,229}
\titleformat{\section}{\normalsize\bfseries\color{accentcolor}}{}{0em}{}[\color{accentcolor}\titlerule]
\titlespacing{\section}{0pt}{10pt}{4pt}
\setlength{\parindent}{0pt}
\newcommand{\banner}[3]{%
\noindent\colorbox{bannercolor}{\parbox{\dimexpr\textwidth+1.2in\relax}{%
\vspace{10pt}\hspace{0.6in}{\color{white}\LARGE\textbf{#1}}\\[4pt]
\hspace{0.6in}{\color{white!80!bannercolor}\small #2}\\[4pt]
\hspace{0.6in}{\color{white!70!bannercolor}\footnotesize #3}\vspace{10pt}}}}"""

T5_INSTRUCTIONS = r"""HEADER: \banner{Full Name}{Job Title / Tagline}{email | phone | city | linkedin}
SECTIONS: \section{Title} — standard structure.
EXPERIENCE: \textbf{Title} \hfill \textit{Dates}\\\textit{Company, Location} then \begin{itemize}[noitemsep,topsep=2pt,leftmargin=*] bullets.
SKILLS: two-column \begin{tabular}{@{}ll@{}} rows of \textbf{Category} & items.
Works for 1 or 2 pages depending on content volume."""


# ============================================================
# TEMPLATE 6 — Timeline (left rule, 1-2 pages)
# ============================================================
T6_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[margin=0.75in,left=0.9in]{geometry}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{titlesec}
\usepackage{xcolor}
\usepackage{tikz}
\definecolor{timelinecolor}{RGB}{16,185,129}
\titleformat{\section}{\normalsize\bfseries\color{timelinecolor}}{}{0em}{}
\titlespacing{\section}{0pt}{12pt}{4pt}
\setlength{\parindent}{0pt}
\newcommand{\tlentry}[3]{%
\noindent\begin{tikzpicture}[remember picture,overlay]
\draw[timelinecolor,line width=1.5pt] (-0.55,0.15) -- (-0.55,-0.35);
\fill[timelinecolor] (-0.55,0.15) circle (3pt);
\end{tikzpicture}%
{\textbf{#1}\hfill\textit{\small#2}}\\{\textit{\small#3}}}"""

T6_INSTRUCTIONS = r"""HEADER: left-aligned: {\Large\textbf{NAME}}\\[2pt]\small contact details.
SECTIONS: \section{Title}
EXPERIENCE/EDUCATION: \tlentry{Title/Degree}{Dates}{Company/Institution, Location} then \begin{itemize}[noitemsep,topsep=2pt,leftmargin=*] bullets.
SKILLS: plain inline lists per category.
The tikz left-bar creates a visual timeline effect — do not add extra tikz commands."""


# ============================================================
# TEMPLATE 7 — Academic / Research (2 pages, comprehensive)
# ============================================================
T7_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{titlesec}
\usepackage{parskip}
\setlength{\parskip}{0pt}
\titleformat{\section}{\normalsize\bfseries\uppercase}{}{0em}{}[\titlerule\vspace{2pt}]
\titlespacing{\section}{0pt}{14pt}{6pt}
\newcommand{\pub}[3]{\item\textbf{#1.} \textit{#2}. #3.}"""

T7_INSTRUCTIONS = r"""HEADER: center {\Large\textbf{Name}}\\[4pt] contact | website | ORCID (if available).
SECTIONS (in order): Summary/Objective, Education, Research Experience, Publications, Projects, Skills, Awards, Certifications.
EXPERIENCE/EDUCATION: standard bold title + italic org + date + location + \begin{itemize} bullets.
PUBLICATIONS: \begin{itemize}[noitemsep] with \pub{Title}{Journal/Conf}{Year, DOI}.
Designed for 2-page comprehensive profiles — do NOT compress content."""


# ============================================================
# TEMPLATE 8 — Recruiter Friendly (wide margins, easy scan, 1 page)
# ============================================================
T8_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[top=0.6in,bottom=0.6in,left=0.7in,right=0.7in]{geometry}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{tabularx}
\definecolor{rulecol}{RGB}{99,102,241}
\titleformat{\section}{\normalsize\bfseries}{}{0em}{}[\color{rulecol}\titlerule]
\titlespacing{\section}{0pt}{10pt}{4pt}
\setlength{\parindent}{0pt}
\newcommand{\rjob}[4]{{\textbf{#1}}\hfill{\textbf{#2}}\\{\textit{#3}}\hfill{\textit{#4}}\vspace{2pt}}"""

T8_INSTRUCTIONS = r"""HEADER: two-column via tabularx: left=NAME+title, right=contact details.
\begin{tabularx}{\textwidth}{@{}X r@{}}\textbf{\Large NAME} & email | phone\\\textit{Target Role} & city | linkedin\end{tabularx}\hrule\vspace{6pt}
SECTIONS: \section{Title}
EXPERIENCE: \rjob{Title}{Company}{Department}{Dates} then \begin{itemize}[noitemsep,topsep=2pt,leftmargin=*,label=\textendash] bullets with quantified achievements.
SKILLS: tag-style inline: \textbf{Category:} skill1, skill2, skill3
Keep to 1 page — omit older than 7 years experience."""


# ============================================================
# TEMPLATE 9 — Graduate / Entry-Level (education first, 1 page)
# ============================================================
T9_PREAMBLE = r"""\documentclass[letterpaper,10.5pt]{article}
\usepackage[margin=0.65in]{geometry}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{titlesec}
\usepackage{xcolor}
\definecolor{headcol}{RGB}{30,58,138}
\titleformat{\section}{\small\bfseries\color{headcol}\uppercase\scshape}{}{0em}{}[\color{headcol!40}\hrule height 0.6pt]
\titlespacing{\section}{0pt}{8pt}{3pt}
\setlength{\parindent}{0pt}
\newcommand{\school}[4]{{\textbf{#1}\hfill\textit{#2}}\\{#3\hfill#4}}
\newcommand{\proj}[2]{{\textbf{#1} \textit{\small| #2}}}"""

T9_INSTRUCTIONS = r"""HEADER: center {\Large\textbf{NAME}}\\[2pt]\small contact with \textbar{} separators.
SECTION ORDER (education first): Education, Skills, Projects, Experience (internships), Certifications, Achievements.
EDUCATION: \school{Degree \& Branch}{Grad Year}{Institution}{CGPA: X.X}
PROJECTS: \proj{Name}{Tech Stack} then \begin{itemize}[noitemsep,topsep=1pt,leftmargin=*] bullets. Show 3-4 strong projects.
EXPERIENCE: internships only — same format as projects with dates.
Designed for fresh graduates — do not leave any section empty, expand projects instead."""


# ============================================================
# TEMPLATE 10 — Senior / Two-Page Detailed (comprehensive)
# ============================================================
T10_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[top=0.7in,bottom=0.7in,left=0.7in,right=0.7in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\usepackage{titlesec}
\usepackage{xcolor}
\usepackage{tabularx}
\definecolor{darkcol}{RGB}{15,23,42}
\definecolor{accentcol}{RGB}{79,70,229}
\titleformat{\section}{\normalsize\bfseries\color{darkcol}}{}{0em}{}[\color{accentcol}\titlerule\vspace{-1pt}]
\titlespacing{\section}{0pt}{12pt}{5pt}
\setlength{\parindent}{0pt}
\newcommand{\seniorjob}[4]{%
\noindent{\textbf{#1}\hfill\textit{#2}}\\%
{\textit{\small#3}\hfill\textit{\small#4}}\vspace{2pt}}
\newcommand{\skill}[2]{\textbf{#1:} #2\\[2pt]}"""

T10_INSTRUCTIONS = r"""HEADER: \begin{tabularx}{\textwidth}{@{}X r@{}}{\LARGE\textbf{NAME}} & \href{mailto:e}{email}\\{\large\textit{Senior Title}} & phone $\bullet$ city\\& \href{url}{linkedin} $\bullet$ \href{url}{github}\end{tabularx}\vspace{4pt}\hrule\vspace{4pt}
SECTIONS (comprehensive, 2 pages): Executive Summary (3-4 lines), Core Competencies (3-col skill grid), Professional Experience (detailed with 5-7 bullets each), Key Projects, Education, Certifications, Publications/Patents (if any).
EXPERIENCE: \seniorjob{Title}{Company}{Team/Division}{Dates} then \begin{itemize}[noitemsep,topsep=2pt,leftmargin=*] with quantified achievements.
SKILLS: \skill{Category}{comma list} for each category.
CORE COMPETENCIES: \begin{tabular}{@{}lll@{}} skill & skill & skill \\ ... \end{tabular}
Designed for 8+ years experience — spread to full 2 pages with detail."""


# ============================================================
# Registry
# ============================================================
TEMPLATES: Dict[str, dict] = {
    "professional": {
        "label": "Professional",
        "pages": "1-2",
        "tag": "Recommended for MNCs",
        "preamble": T1_PREAMBLE,
        "instructions": T1_INSTRUCTIONS,
    },
    "executive": {
        "label": "Executive",
        "pages": "1-2",
        "tag": "Senior roles",
        "preamble": T2_PREAMBLE,
        "instructions": T2_INSTRUCTIONS,
    },
    "tech-minimal": {
        "label": "Tech Minimal",
        "pages": "1",
        "tag": "1 page · Startups",
        "preamble": T3_PREAMBLE,
        "instructions": T3_INSTRUCTIONS,
    },
    "two-column": {
        "label": "Two Column",
        "pages": "1",
        "tag": "1 page · Compact",
        "preamble": T4_PREAMBLE,
        "instructions": T4_INSTRUCTIONS,
    },
    "modern-banner": {
        "label": "Modern Banner",
        "pages": "1-2",
        "tag": "Eye-catching",
        "preamble": T5_PREAMBLE,
        "instructions": T5_INSTRUCTIONS,
    },
    "timeline": {
        "label": "Timeline",
        "pages": "1-2",
        "tag": "Visual · Creative",
        "preamble": T6_PREAMBLE,
        "instructions": T6_INSTRUCTIONS,
    },
    "academic": {
        "label": "Academic",
        "pages": "2",
        "tag": "2 pages · Research",
        "preamble": T7_PREAMBLE,
        "instructions": T7_INSTRUCTIONS,
    },
    "recruiter": {
        "label": "Recruiter Friendly",
        "pages": "1",
        "tag": "1 page · Easy scan",
        "preamble": T8_PREAMBLE,
        "instructions": T8_INSTRUCTIONS,
    },
    "graduate": {
        "label": "Graduate",
        "pages": "1",
        "tag": "1 page · Freshers",
        "preamble": T9_PREAMBLE,
        "instructions": T9_INSTRUCTIONS,
    },
    "senior": {
        "label": "Senior / Detailed",
        "pages": "2",
        "tag": "2 pages · 8+ yrs exp",
        "preamble": T10_PREAMBLE,
        "instructions": T10_INSTRUCTIONS,
    },
}


def get_template(template_id: str) -> dict:
    """Return template dict or fall back to professional."""
    return TEMPLATES.get(template_id, TEMPLATES["professional"])


def list_templates() -> list:
    """Return metadata list for the frontend (no preamble/instructions)."""
    return [
        {
            "id": tid,
            "label": t["label"],
            "pages": t["pages"],
            "tag": t.get("tag", ""),
        }
        for tid, t in TEMPLATES.items()
    ]
