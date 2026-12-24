"""Make a resume fit on one page, whatever the template.

Tightening the line spacing only rescues resumes that run over by a few lines.
Here the whole body is set in a box, on a sheet that keeps growing in
proportion until everything fits, and that box is printed scaled to the real
page. Nothing is cut and links keep working. TeX does the search itself, so
this costs one extra compile.
"""
from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass

#: Below this body size (pt) a printed resume is hard to read; the user is told.
READABLE_PT = 7.5
_MIN_PERCENT = 45

_PAGE_BREAKS = re.compile(r"\\(?:newpage|clearpage|cleardoublepage|pagebreak(?:\[\d\])?)(?![a-zA-Z])")
_MARGIN = "0.4in"

_BOX = r"""\newsavebox{\rzbox}
\newlength{\rzwide}
\newlength{\rzhigh}
\newcount\rzscale
\rzscale=100
\newcommand{\rzmeasure}{%
\setlength{\rzwide}{\dimexpr\textwidth*100/\rzscale\relax}%
\sbox{\rzbox}{\begin{minipage}[t]{\rzwide}@RAGGED@\rzbody\end{minipage}}%
\setlength{\rzhigh}{\dimexpr(\ht\rzbox+\dp\rzbox)*\rzscale/100\relax}}
\newcommand{\rzfit}{\rzmeasure
\ifdim\rzhigh>\dimexpr\textheight-14pt\relax
\ifnum\rzscale>@MIN@
\advance\rzscale by -1
\expandafter\expandafter\expandafter\rzfit
\fi\fi}
"""


@dataclass
class Layout:
    pages: int = 0
    cut_off: bool = False  # text runs past the edge of a page and is lost
    body_pt: float = 0.0


def measure(pdf_bytes: bytes) -> Layout:
    """What a reader sees. The invisible watermark is ignored."""
    import pdfplumber

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            sizes: Counter[float] = Counter()
            out = Layout(pages=len(pdf.pages))
            for page in pdf.pages:
                for char in page.chars:
                    if not char["text"].strip() or char.get("non_stroking_color") in ((1, 1, 1), (1,), 1) and char["size"] < 6:
                        continue
                    sizes[round(char["size"], 1)] += 1
                    if char["bottom"] > page.height + 1 or char["x1"] > page.width + 1:
                        out.cut_off = True
            out.body_pt = sizes.most_common(1)[0][0] if sizes else 0.0
            return out
    except Exception:
        return Layout()


def _halve(match: re.Match[str]) -> str:
    return f"{match[1]}={float(match[2]) / 2:g}{match[3]}"


def fit_source(latex: str) -> str:
    """The same document, set to shrink itself onto one page."""
    head, _, rest = latex.partition("\\begin{document}")
    body, _, _ = rest.rpartition("\\end{document}")
    body = _PAGE_BREAKS.sub("", body).strip()
    if "{geometry}" in head:
        margins = f"\\geometry{{margin={_MARGIN},nohead,nofoot}}"
    else:
        margins = (
            f"\\setlength{{\\textwidth}}{{\\dimexpr\\paperwidth-{_MARGIN}-{_MARGIN}\\relax}}\n"
            f"\\setlength{{\\textheight}}{{\\dimexpr\\paperheight-{_MARGIN}-{_MARGIN}\\relax}}\n"
            f"\\setlength{{\\oddsidemargin}}{{\\dimexpr{_MARGIN}-1in\\relax}}\n"
            "\\setlength{\\headheight}{0pt}\\setlength{\\headsep}{0pt}\\setlength{\\topskip}{0pt}\n"
            f"\\setlength{{\\topmargin}}{{\\dimexpr{_MARGIN}-1in\\relax}}")
    # Some templates already pull their lines together; more would make them overlap.
    roomy = "{enumitem}" in head and "\\vspace{-" not in head
    lists = "\\setlist{nosep,topsep=1pt}\n" if roomy else "\\setlist{parsep=1.5pt,partopsep=0pt}\n" if "{enumitem}" in head else ""
    # Generous gaps go first, so that the text has to shrink less.
    if roomy:
        body = re.sub(r"\b(itemsep|topsep)=(\d+(?:\.\d+)?)(pt|mm)", _halve, body)
    head = re.sub(r"(\\titlespacing\{\\section\}\{0pt\})\{\d+pt\}\{\d+pt\}", r"\1{4pt}{2pt}", head)
    ragged = "\\raggedright" if re.search(r"(?m)^\\raggedright", head) else ""
    box = _BOX.replace("@RAGGED@", ragged).replace("@MIN@", str(_MIN_PERCENT))
    return (
        f"{head.rstrip()}\n\\usepackage{{graphicx}}\n{margins}\n{lists}\\linespread{{0.96}}\n{box}"
        "\\begin{document}\n\\pagestyle{empty}\n\\newcommand{\\rzbody}{%\n" + body + "\n\\par}\n\\rzfit\n"
        "\\noindent\\scalebox{\\ifnum\\rzscale=100 1\\else 0.\\the\\rzscale\\fi}{\\usebox{\\rzbox}}\n\\end{document}\n")
