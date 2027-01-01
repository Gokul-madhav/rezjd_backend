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
# TEMPLATE 1 — Professional (MNC standard, Jake's style, 10.5pt)
# ============================================================
T1_PREAMBLE = r"""\documentclass[letterpaper,10.5pt]{article}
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
\pagestyle{fancy}
\fancyhf{}
\fancyfoot{}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}
\addtolength{\oddsidemargin}{-0.5in}
\addtolength{\evensidemargin}{-0.5in}
\addtolength{\textwidth}{1.0in}
\addtolength{\topmargin}{-0.65in}
\addtolength{\textheight}{1.3in}
\urlstyle{same}
\raggedbottom
\raggedright
\setlength{\tabcolsep}{0in}
\titleformat{\section}{\vspace{-4pt}\scshape\raggedright\normalsize\bfseries}{}{0em}{}[\color{black}\titlerule\vspace{-3pt}]
\newcommand{\resumeItem}[1]{\item\small{#1}\vspace{-1.5pt}}
\newcommand{\resumeSubheading}[4]{\vspace{-1pt}\item\begin{tabular*}{0.97\textwidth}[t]{l@{\extracolsep{\fill}}r}\textbf{\small#1} & \small #2\\\textit{\small#3} & \textit{\small #4}\\\end{tabular*}\vspace{-1pt}}
\newcommand{\resumeProjectHeading}[2]{\item\begin{tabular*}{0.97\textwidth}{l@{\extracolsep{\fill}}r}\textbf{\small#1} \textit{\small$|$ #2}\\\end{tabular*}\vspace{-1pt}}
\newcommand{\resumeSubHeadingListStart}{\begin{itemize}[leftmargin=0.1in, label={}]}
\newcommand{\resumeSubHeadingListEnd}{\end{itemize}\vspace{-2pt}}
\newcommand{\resumeItemListStart}{\begin{itemize}[leftmargin=0.18in, itemsep=0pt, topsep=1pt]}
\newcommand{\resumeItemListEnd}{\end{itemize}\vspace{-2pt}}"""

T1_INSTRUCTIONS = r"""Use the preamble EXACTLY as given. Then write \begin{document}...\end{document}.
HEADER: \begin{center}{\Large \textbf{NAME}}\\[3pt]\small City, State \;$\cdot$\; Phone \;$\cdot$\; \href{mailto:email}{email} \;$\cdot$\; \href{url}{LinkedIn}\end{center}\vspace{-8pt}
SUMMARY: \section{Summary}\vspace{2pt}\small{2-3 sentence professional summary paragraph.}\vspace{2pt}
SKILLS: \section{Skills}\vspace{3pt}\begin{tabularx}{\textwidth}{@{}l@{\hspace{2em}}>{\raggedright\arraybackslash}X@{}}\small\textbf{Category} & \small items\\[2pt]...\end{tabularx}\vspace{2pt}
EXPERIENCE: \section{Experience}\resumeSubHeadingListStart then \resumeSubheading{Title}{Date}{Company}{Location} then \resumeItemListStart \resumeItem{bullet} \resumeItemListEnd. End with \resumeSubHeadingListEnd.
PROJECTS: \section{Projects}\resumeSubHeadingListStart then \resumeProjectHeading{Project Name}{Tech Stack} then \resumeItemListStart \resumeItem{bullet} \resumeItemListEnd for each project. End with \resumeSubHeadingListEnd.
EDUCATION: \section{Education}\resumeSubHeadingListStart then \resumeSubheading{Institution}{Location}{Degree | CGPA/Grade}{Date} then \resumeSubHeadingListEnd.
CERTIFICATIONS: \section{Certifications}\vspace{3pt}\small{cert1 \;$\cdot$\; cert2 \;$\cdot$\; cert3}\vspace{2pt}
ACHIEVEMENTS: \section{Achievements \& Activities}\resumeSubHeadingListStart then \item\small{\textbf{Title:} Description.} for each. End with \resumeSubHeadingListEnd.
Section order: Summary, Skills, Experience, Projects, Education, Certifications, Achievements. Omit empty sections.
IMPORTANT: Include ALL sections from the user's resume. Escape special LaTeX chars (\& \% \$ \# \_). Omit a section the resume does not have."""


# ============================================================
# TEMPLATE 2 — Executive Centered (clean, achievements grid, 1-2 pages)
# ============================================================
T2_PREAMBLE = r"""\documentclass[a4paper,10pt]{article}
\usepackage[margin=0.45in]{geometry}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{tabularx}
\usepackage{array}
\usepackage{xcolor}
\usepackage{fontawesome5}
\usepackage{multicol}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\definecolor{headergray}{RGB}{90,90,90}
\definecolor{linegray}{RGB}{150,150,150}
\titleformat{\section}{\large\bfseries\centering}{}{0em}{}[\vspace{-2pt}\titlerule]
\titlespacing{\section}{0pt}{6pt}{4pt}
\newcommand{\company}[2]{\textbf{\large #1}\hfill #2}
\newcommand{\role}[2]{\textbf{#1}\hfill #2}"""

T2_INSTRUCTIONS = r"""HEADER: centered layout:
\begin{center}{\LARGE\bfseries FULL NAME}\vspace{2pt}\par
{\large\color{headergray} Job title}\vspace{3pt}\par
Phone \; $\bullet$ \; Email \; $\bullet$ \; LinkedIn \; $\bullet$ \; City, State\end{center}
SECTIONS: use \section*{Title} for each section (Summary, Skills, Experience, Education, Key Achievements, Certifications, Projects).
SUMMARY: a concise 2-3 sentence paragraph.
SKILLS: centered dot-separated list: Skill1 \,$\cdot$\, Skill2 \,$\cdot$\, Skill3 wrapped in \begin{center}...\end{center}.
EXPERIENCE: for each role: \company{Company Name}{City, State}\par\role{Job Title}{MM/YYYY -- MM/YYYY or Present}, then \begin{itemize}[leftmargin=15pt,itemsep=1pt,topsep=2pt] with 4-6 quantified achievement bullets. Separate roles with \vspace{4pt}.
EDUCATION: \company{University}{City, State}\par Degree \hfill Date.
KEY ACHIEVEMENTS: use \begin{tabularx}{\textwidth}{X X X} grid with \textbf{\faStar\ Title} or \textbf{\faAward\ Title} in each column, followed by \\[4pt] and a description paragraph. Use icons \faStar, \faAward, \faTrophy, \faCheck etc.
CERTIFICATIONS: simple list or inline.
IMPORTANT: Include ALL sections from the user's resume. Escape special LaTeX chars. Omit a section the resume does not have."""


# ============================================================
# TEMPLATE 3 — Tech Student (tcolorbox sections, icons, 1 page)
# ============================================================
T3_PREAMBLE = r"""\documentclass[a4paper,11pt]{article}
\usepackage{latexsym}
\usepackage{xcolor}
\usepackage{float}
\usepackage{ragged2e}
\usepackage[empty]{fullpage}
\usepackage{wrapfig}
\usepackage{tabularx}
\usepackage{titlesec}
\usepackage{geometry}
\usepackage{verbatim}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{fancyhdr}
\usepackage{fontawesome5}
\usepackage{multicol}
\usepackage[T1]{fontenc}
\setlength{\multicolsep}{0pt}
\pagestyle{fancy}
\fancyhf{}
\fancyfoot{}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}
\geometry{left=1.4cm, top=0.8cm, right=1.2cm, bottom=1cm}
\usepackage[most]{tcolorbox}
\tcbset{
	frame code={},
	center title,
	left=0pt,
	right=0pt,
	top=0pt,
	bottom=0pt,
	colback=gray!20,
	colframe=white,
	width=\dimexpr\textwidth\relax,
	enlarge left by=-2mm,
	boxsep=4pt,
	arc=0pt,outer arc=0pt,
}
\urlstyle{same}
\raggedright
\setlength{\tabcolsep}{0in}
\titleformat{\section}{\vspace{-4pt}\scshape\raggedright\large}{}{0em}{}[\color{black}\titlerule\vspace{-7pt}]
\newcommand{\resumeItem}[2]{\item{\textbf{#1}{\hspace{0.5mm}#2\vspace{-0.5mm}}}}
\newcommand{\resumePOR}[3]{\vspace{0.5mm}\item\begin{tabular*}{0.97\textwidth}[t]{l@{\extracolsep{\fill}}r}\textbf{#1}\hspace{0.3mm}#2 & \textit{\small{#3}}\end{tabular*}\vspace{-2mm}}
\newcommand{\resumeSubheading}[4]{\vspace{0.5mm}\item\begin{tabular*}{0.98\textwidth}[t]{l@{\extracolsep{\fill}}r}\textbf{#1} & \textit{\footnotesize{#4}}\\\textit{\footnotesize{#3}} & \footnotesize{#2}\\\end{tabular*}\vspace{-2.4mm}}
\newcommand{\resumeProject}[4]{\vspace{0.5mm}\item\begin{tabular*}{0.98\textwidth}[t]{l@{\extracolsep{\fill}}r}\textbf{#1} & \textit{\footnotesize{#3}}\\\footnotesize{\textit{#2}} & \footnotesize{#4}\end{tabular*}\vspace{-2.4mm}}
\newcommand{\resumeSubItem}[2]{\resumeItem{#1}{#2}\vspace{-4pt}}
\renewcommand{\labelitemi}{$\vcenter{\hbox{\tiny$\bullet$}}$}
\newcommand{\resumeSubHeadingListStart}{\begin{itemize}[leftmargin=*,labelsep=0mm]}
\newcommand{\resumeHeadingSkillStart}{\begin{itemize}[leftmargin=*,itemsep=1.7mm, rightmargin=2ex]}
\newcommand{\resumeItemListStart}{\begin{justify}\begin{itemize}[leftmargin=3ex, rightmargin=2ex, noitemsep,labelsep=1.2mm,itemsep=0mm]\small}
\newcommand{\resumeSubHeadingListEnd}{\end{itemize}\vspace{2mm}}
\newcommand{\resumeHeadingSkillEnd}{\end{itemize}\vspace{-2mm}}
\newcommand{\resumeItemListEnd}{\end{itemize}\end{justify}\vspace{-2mm}}
\newcommand{\cvsection}[1]{\vspace{2mm}\begin{tcolorbox}\textbf{\large #1}\end{tcolorbox}\vspace{-4mm}}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\newcolumntype{R}{>{\raggedleft\arraybackslash}X}
\newcolumntype{C}{>{\centering\arraybackslash}X}"""

T3_INSTRUCTIONS = r"""HEADER: use tabularx for a two-column header:
\begin{tabularx}{\linewidth}{L r}\\
\textbf{\Large NAME} & {\raisebox{0.0\height}{\footnotesize \faPhone}\ +91-phone}\\
{Degree} & \href{mailto:email}{\raisebox{0.0\height}{\footnotesize \faEnvelope}\ {email}}\\
{Branch} & \href{github}{\raisebox{0.0\height}{\footnotesize \faGithub}\ {GitHub Profile}}\\
{Institution, City} & \href{linkedin}{\raisebox{0.0\height}{\footnotesize \faLinkedin}\ {LinkedIn Profile}}
\end{tabularx}
SECTIONS: use \section{\textbf{Section Title}} for each section.
EDUCATION: \resumeSubHeadingListStart then \resumeSubheading{Degree}{CGPA: X.X, or empty}{Institution, City}{Year Range} then \resumeSubHeadingListEnd.
PROJECTS: \resumeSubHeadingListStart then for each project \resumeProject{Project Name}{Description}{}{} then \resumeItemListStart \item{bullet} \resumeItemListEnd, with \vspace{-2mm} between projects. End with \resumeSubHeadingListEnd.
EXPERIENCE: \resumeSubHeadingListStart then \resumeSubheading{Role}{Location}{Company}{Date Range} then \resumeItemListStart \item{bullet} \resumeItemListEnd. End with \resumeSubHeadingListEnd.
SKILLS: \begin{itemize}[leftmargin=0.05in, label={}]\small{\item{\textbf{Category}{: items}\\}} for each skill category, end with \end{itemize}.
POSITIONS OF RESPONSIBILITY: \resumeSubHeadingListStart then \resumePOR{Role}{Organization}{Date} then bullets. End with \resumeSubHeadingListEnd.
ACHIEVEMENTS: same \resumePOR format or \resumeSubHeadingListStart with bullets.
IMPORTANT: Include ALL sections from the user's resume. Escape special LaTeX chars (\& \% \$ \# \_). Omit a section the resume does not have. Never invent or pad content. Use \fontfamily{cmr}\selectfont at start of document."""


# ============================================================
# TEMPLATE 4 — Compact Header Box (olive accent, 1 page)
# ============================================================
T4_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[margin=0.45in]{geometry}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{parskip}
\definecolor{accent}{RGB}{128,112,48}
\definecolor{headerbg}{RGB}{246,246,242}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\titleformat{\section}{\Large\bfseries\color{accent}}{}{0em}{}
\titlespacing{\section}{0pt}{4pt}{2pt}
\newcommand{\jobtitle}[3]{\textbf{#1}\hfill{\color{accent}\textbf{#2}}\par\textit{#3}\vspace{2pt}}"""

T4_INSTRUCTIONS = r"""HEADER: use a colored header box:
\colorbox{headerbg}{\parbox{\dimexpr\textwidth-2\fboxsep}{
\vspace{6pt}{\fontsize{18}{20}\selectfont\bfseries\color{accent} FULL NAME}\vspace{4pt}\par
\textbf{Target Role}\hspace{6pt}|\hspace{6pt}City\hspace{6pt}|\hspace{6pt}Phone\hspace{6pt}|\hspace{6pt}Email\hspace{6pt}|\hspace{6pt}LinkedIn\vspace{8pt}\par
2-3 sentence professional summary paragraph.\vspace{6pt}}}
SECTIONS: use \section*{Title} for each section.
EXPERIENCE (\section*{Work Experience}): for each role use \jobtitle{Title}{MM/YYYY -- MM/YYYY or Present}{Company, City, State} then \begin{itemize}[leftmargin=14pt,itemsep=1pt,topsep=1pt] with 3-5 achievement bullets. Separate roles with \vspace{2pt}.
SKILLS (\section*{Skills}): pipe-separated inline list of skills using \textbar{} as separator.
SOFTWARE (\section*{Software}): pipe-separated inline list of tools/software.
EDUCATION (\section*{Education}): \textbf{Degree}\par\textit{Institution}\par Year, and CGPA or percentage if the resume gives one.
CERTIFICATIONS (\section*{Certifications}): list format.
PROJECTS, ACHIEVEMENTS: include if present in resume.
IMPORTANT: Include ALL sections from the user's resume. Escape special LaTeX chars. Omit a section the resume does not have."""


# ============================================================
# TEMPLATE 5 — Modern Two-Column (icons, dark theme, 1-2 pages)
# ============================================================
T5_PREAMBLE = r"""\documentclass[letterpaper,10.5pt]{article}
\usepackage[margin=0.45in]{geometry}
\usepackage[hidelinks]{hyperref}
\usepackage{enumitem}
\usepackage{tabularx}
\usepackage{array}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{fontawesome5}
\usepackage{multicol}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\definecolor{dark}{RGB}{50,50,50}
\definecolor{graytext}{RGB}{100,100,100}
\color{dark}
\titleformat{\section}{\Large\bfseries}{}{0em}{}[\vspace{-2pt}\titlerule]
\titlespacing{\section}{0pt}{6pt}{4pt}
\usepackage{etoolbox}
\newcommand{\roleblock}[4]{\par{\Large #1\par}\textbf{#2}\par\small\ifblank{#3}{}{\faCalendar\ #3\hspace{12pt}}\ifblank{#4}{}{\faMapMarker*\ #4}\par\vspace{3pt}}"""

T5_INSTRUCTIONS = r"""HEADER: left-aligned large bold name: {\fontsize{30}{34}\selectfont\bfseries FULL NAME}, then {\Large\bfseries\color{graytext} Job title}.
CONTACT: \faPhone\ phone \hspace{20pt} \faAt\ email \hspace{20pt} \faLink\ linkedin, then \faMapMarker*\ City, State on next line.
LAYOUT: two-column using minipages: \begin{minipage}[t]{0.58\textwidth}...LEFT...\end{minipage}\hfill\begin{minipage}[t]{0.37\textwidth}...RIGHT...\end{minipage}\vfill
LEFT COLUMN — \section*{SUMMARY} (2-3 sentence paragraph), then \section*{EXPERIENCE} with each role as \roleblock{Title}{Company}{Date Range}{City, State} then \begin{itemize}[leftmargin=15pt,itemsep=2pt] bullets. Separate roles with \hrule\vspace{6pt}. Then \section*{EDUCATION} with same \roleblock format (no bullets).
RIGHT COLUMN — \section*{ACHIEVEMENTS} with icon entries: \faIcon\hspace{8pt}\textbf{Title}\par Description, separated by \hrule with \vspace{8pt}. Use icons like \faComments, \faBolt, \faHeart, \faCheck.
Then \section*{SKILLS} as \begin{tabular}{p{0.45\linewidth}p{0.45\linewidth}} with \textbf{Category} & its items when the resume groups its skills; otherwise one plain comma-separated line and no table.
Then \section*{COURSES} or \section*{CERTIFICATIONS} with \textbf{Name}\par Description, separated by \hrule.
Then \section*{PASSIONS} or \section*{INTERESTS} with icon entries similar to achievements.
IMPORTANT: Include ALL sections from the user's resume. Escape special LaTeX chars. Omit a section the resume does not have. Never invent or pad content."""


# ============================================================
# TEMPLATE 6 — Blue Accent (clean, modern, 1-2 pages)
# ============================================================
T6_PREAMBLE = r"""\documentclass[letterpaper,10pt]{article}
\usepackage[margin=0.5in]{geometry}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{multicol}
\usepackage{array}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\definecolor{blueaccent}{RGB}{0,120,215}
\titleformat{\section}{\large\bfseries}{}{0em}{}[\color{blueaccent}\titlerule]
\titlespacing{\section}{0pt}{5pt}{3pt}
\newcommand{\contactbox}[1]{\colorbox{black}{\parbox{\dimexpr\textwidth-2\fboxsep}{\color{white}\small #1}}}
\newcommand{\jobhead}[2]{\par\textbf{#1}\hfill #2\par}"""

T6_INSTRUCTIONS = r"""HEADER: left-aligned split-color name: {\fontsize{26}{30}\selectfont\bfseries FIRSTNAME {\color{blueaccent} LASTNAME}}, then \vspace{4pt}.
CONTACT BAR: \contactbox{City, State ZIP \;|\; Phone \;|\; Email} — produces a black bar with white text.
SECTIONS: use \section*{Title} for each section (Professional Summary, Work History, Skills, Education, Certifications, Projects, Achievements).
SUMMARY: a concise 2-4 sentence paragraph — no bullets.
WORK HISTORY: for each role: \jobhead{Title}{MM/YYYY to MM/YYYY or Current}\par Company -- City, State, then \begin{itemize}[leftmargin=15pt,itemsep=1pt] with 4-6 achievement bullets per role. Separate roles with \vspace{4pt}.
SKILLS: two-column layout: \begin{multicols}{2}\begin{itemize}[leftmargin=15pt,itemsep=1pt] ... \end{itemize}\columnbreak\begin{itemize}[leftmargin=15pt,itemsep=1pt] ... \end{itemize}\end{multicols}.
EDUCATION: \textbf{Degree}\par Institution -- City, State\par Date range exactly as the resume gives it (2020 to 2024), and CGPA or percentage if the resume gives one.
CERTIFICATIONS: \textbf{Cert Name}\par Issuing Body, with \vspace{2pt} between entries.
IMPORTANT: Include ALL sections from the user's resume. Escape special LaTeX chars in content. Omit a section the resume does not have."""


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
# TEMPLATE 8 — Recruiter Friendly (navy-gold, icons, 1 page)
# ============================================================
T8_PREAMBLE = r"""\documentclass[letterpaper,10pt]{article}
\usepackage[margin=0.55in]{geometry}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{fontawesome5}
\usepackage{titlesec}
\usepackage{tabularx}
\definecolor{navy}{RGB}{28,42,102}
\definecolor{gold}{RGB}{255,195,40}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\titleformat{\section}{\Large\bfseries\color{navy}}{}{0em}{}
\titlespacing{\section}{0pt}{8pt}{3pt}
\newcommand{\contactbar}[3]{%
\colorbox{navy}{\parbox{\dimexpr\textwidth-2\fboxsep}{\vspace{8pt}\centering{\color{gold}%
\faEnvelope\hspace{5pt}\textbf{#1}\hspace{35pt}%
\faPhone\hspace{5pt}\textbf{#2}\hspace{35pt}%
\faMapMarker*\hspace{5pt}\textbf{#3}}\vspace{8pt}}}}
\usepackage{etoolbox}
\newcommand{\jobblock}[3]{\textbf{\large #1}\par #2\ifblank{#3}{}{\hspace{5pt}\faMapMarker*\ #3}}"""

T8_INSTRUCTIONS = r"""HEADER: centered large name in navy color: {\fontsize{30}{34}\selectfont\color{navy} FULL NAME}, then {\Large Job title}, then \vspace{8pt}.
CONTACT BAR: \contactbar{email, then the LinkedIn and GitHub links if the resume has them}{phone}{city, country} — produces a navy bar with gold icons.
SECTIONS: use \section*{Title} for each section (Summary, Skills, Work Experience, Education, Certifications and Training, Achievements).
SUMMARY: \begin{itemize}[leftmargin=18pt,itemsep=3pt] with 2-3 strong bullet points summarising the candidate.
SKILLS: plain comma-separated keywords — no bullets.
EXPERIENCE: for each role: \jobblock{Title -- Department}{Company Name}{City, Country} then \hfill\faCalendar\ Date Range (leave the icon out when there is no date; for a project put its tech stack in the second field and leave the third empty), then \begin{itemize}[leftmargin=18pt,itemsep=3pt] with 4-7 quantified achievement bullets per role.
EDUCATION: \textbf{Degree}, then Institution \faMapMarker*\ Location \hfill \faCalendar\ Year.
CERTIFICATIONS: \begin{itemize}[leftmargin=18pt,itemsep=2pt] bullets.
ACHIEVEMENTS: \begin{itemize}[leftmargin=18pt,itemsep=2pt] bullets.
IMPORTANT: Include ALL sections from the user's resume. Escape special LaTeX chars in content. Omit a section the resume does not have."""


# ============================================================
# TEMPLATE 9 — Graduate / Entry-Level (two-column sidebar, 1 page)
# ============================================================
T9_PREAMBLE = r"""\documentclass[12pt,a4paper]{article}
\usepackage[margin=0.7in]{geometry}
\usepackage{xcolor}
\usepackage{tabularx}
\usepackage{array}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{tikz}
\usepackage{parskip}
\definecolor{bg}{RGB}{245,245,245}
\definecolor{line}{RGB}{220,220,220}
\definecolor{text}{RGB}{40,40,40}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\newcommand{\sidebar}[1]{\begin{minipage}[t]{0.28\textwidth}#1\end{minipage}}
\newcommand{\mainbody}[1]{\begin{minipage}[t]{0.66\textwidth}#1\end{minipage}}
\newcommand{\sechead}[1]{\par\addvspace{8pt}{\large\textbf{#1}\par}\vspace{1pt}\rule{25pt}{1pt}\par\vspace{4pt}}
\newcommand{\skillbar}[2]{{\small\textbf{#1}}\par\vspace{2pt}\rule{#2\linewidth}{3pt}\vspace{8pt}}
\newcommand{\jobentry}[3]{\textbf{#1}\hfill{\small #2}\par\vspace{2pt}\textit{#3}\par\vspace{2pt}}"""

T9_INSTRUCTIONS = r"""LAYOUT: This template uses a two-column sidebar layout. Structure the document body as follows:
\begin{document}\color{text}\begin{center}\begin{minipage}{1.0\textwidth}
HEADER: Large bold FIRST NAME then LAST NAME on separate lines ({\fontsize{28}{30}\selectfont\textbf{NAME}}), followed by job title, then \hrule.
BODY: \sidebar{...}\hfill\vrule width 0.5pt\hfill\mainbody{...}
LEFT SIDEBAR — use \sechead{INFO} for contact details (ADDRESS, PHONE, EMAIL each as \small\textbf{LABEL} then \footnotesize content).
Then \sechead{SKILLS} with, for each skill category, {\small\textbf{Category}}\par{\footnotesize items, comma-separated}\par\vspace{6pt}. Never show a skill level or proficiency bar.
Then \sechead{LANGUAGES} in the same form, only if the resume lists spoken languages.
RIGHT MAIN — use \sechead{PROFILE} for a professional summary paragraph.
Then \hrule, then \sechead{EMPLOYMENT HISTORY} or \sechead{EXPERIENCE}.
Each job: \jobentry{Title, Company}{Location}{Date range} then \begin{itemize}[leftmargin=*,itemsep=2pt] bullets \end{itemize}.
Then \sechead{EDUCATION}, \sechead{PROJECTS}, \sechead{CERTIFICATIONS}, \sechead{ACHIEVEMENTS} as relevant.
Close with \end{minipage}\end{center}\end{document}.
IMPORTANT: Include ALL sections from the user's resume. Omit a section the resume does not have. Never invent or pad content."""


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
# TEMPLATE 11 — IT Fresher (navy accent, clean, 1 page)
# ============================================================
T11_PREAMBLE = r"""\documentclass[letterpaper,11pt]{article}
\usepackage[margin=0.5in]{geometry}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage{array}
\definecolor{navy}{RGB}{25,45,170}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\titleformat{\section}{\normalsize\bfseries\color{navy}}{}{0em}{}[\titlerule]
\titlespacing{\section}{0pt}{6pt}{2pt}
\newcommand{\edublock}[4]{\par\textbf{\color{navy}#1}\hfill\textbf{\color{navy}#2}\par\vspace{2pt}#3\hfill #4}
\newcommand{\internblock}[4]{\par\textbf{\color{navy}#1}\hfill\textbf{\color{navy}#2}\par\vspace{2pt}\textbf{#3}\hfill\textbf{#4}\par}"""

T11_INSTRUCTIONS = r"""HEADER: centered layout:
\begin{center}{\LARGE\bfseries\color{navy} NAME}\vspace{3pt}\par
{\large Job title}\vspace{6pt}\par
\textbf{Phone} \;|\; \href{mailto:email}{Email} \;|\; \href{url}{LinkedIn} \;|\; \href{url}{Github}\end{center}
SECTIONS: use \section*{SECTION TITLE} (all caps) for each section.
OBJECTIVE: 1-2 sentence paragraph.
EDUCATION: \edublock{Institution, City}{Date Range}{Degree -- Branch}{CGPA: X.X, or empty}
SKILLS: categorized format — \textbf{\color{navy}Category Name}\par items (comma-separated), with \vspace{4pt} between categories.
CERTIFICATIONS: \textbf{\color{navy}Cert Name, Provider} with \vspace{3pt} between entries.
INTERNSHIPS: \internblock{Role}{Date Range}{Company}{City} then \begin{itemize}[leftmargin=20pt,itemsep=2pt,topsep=2pt] bullets.
PROJECTS: \textbf{\color{navy}Project Name} then \begin{itemize}[leftmargin=20pt,itemsep=2pt,topsep=2pt] bullets.
ACTIVITIES: \textbf{\color{navy}Category} then \begin{itemize}[leftmargin=20pt,itemsep=2pt,topsep=2pt] bullets.
IMPORTANT: Include ALL sections from the user's resume. Escape special LaTeX chars. Omit a section the resume does not have. Designed for freshers: list projects and skills first. Never invent or pad content."""


# ============================================================
# Registry
# ============================================================
TEMPLATES: Dict[str, dict] = {
    "professional": {
        "label": "Professional",
        "pages": "1",
        "tag": "Recommended for MNCs",
        "preamble": T1_PREAMBLE,
        "instructions": T1_INSTRUCTIONS,
    },
    "executive": {
        "label": "Executive Centered",
        "pages": "1-2",
        "tag": "Achievements grid",
        "preamble": T2_PREAMBLE,
        "instructions": T2_INSTRUCTIONS,
    },
    "tech-minimal": {
        "label": "Tech Student",
        "pages": "1",
        "tag": "1 page · CS / Engineering",
        "preamble": T3_PREAMBLE,
        "instructions": T3_INSTRUCTIONS,
    },
    "two-column": {
        "label": "Header Box",
        "pages": "1",
        "tag": "1 page · Olive accent",
        "preamble": T4_PREAMBLE,
        "instructions": T4_INSTRUCTIONS,
    },
    "modern-banner": {
        "label": "Modern Two-Column",
        "pages": "1-2",
        "tag": "Icons · Dark theme",
        "preamble": T5_PREAMBLE,
        "instructions": T5_INSTRUCTIONS,
    },
    "timeline": {
        "label": "Blue Accent",
        "pages": "1-2",
        "tag": "Clean · Black contact bar",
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
        "tag": "Navy-gold · Icons",
        "preamble": T8_PREAMBLE,
        "instructions": T8_INSTRUCTIONS,
    },
    "graduate": {
        "label": "Graduate Sidebar",
        "pages": "1",
        "tag": "1 page · Two-column",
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
    "fresher": {
        "label": "IT Fresher",
        "pages": "1",
        "tag": "1 page · Entry-level",
        "preamble": T11_PREAMBLE,
        "instructions": T11_INSTRUCTIONS,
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
