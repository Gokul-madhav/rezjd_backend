"""
End-to-end check against the RUNNING local backend.

Hits http://127.0.0.1:8000/resume/compile with a real template-1 resume and
verifies the PDF comes back from the local pdflatex engine.

Authentication (Phase 0): /resume/compile now requires a Firebase ID token.
Set REZJD_TEST_ID_TOKEN to a valid token for a test account, otherwise this
script prints SKIPPED and exits 0.

Run:  .venv\\Scripts\\python.exe test_api_live.py
"""
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from app.services.templates import get_template

API = os.getenv("REZJD_TEST_API", "http://127.0.0.1:8000")
TOKEN = os.getenv("REZJD_TEST_ID_TOKEN", "").strip()

if not TOKEN:
    print("SKIPPED: set REZJD_TEST_ID_TOKEN to a Firebase ID token for a test account.")
    sys.exit(0)

AUTH = {"Authorization": f"Bearer {TOKEN}"}

t = get_template("professional")

BODY = r"""
\begin{document}
\begin{center}
{\Large \textbf{Jane Doe}}\\[3pt]
\small Bengaluru, India \;\textperiodcentered\; +91 98765 43210 \;\textperiodcentered\; \href{mailto:jane@example.com}{jane@example.com}
\end{center}
\section{Summary}
\small{Backend engineer with 4 years of experience building Python and FastAPI services.}
\section{Skills}
\vspace{2pt}
\begin{tabular*}{\textwidth}{@{}l@{\hspace{2em}}l@{}}
\small\textbf{Languages} & \small Python, Go, SQL\\
\small\textbf{Frameworks} & \small FastAPI, Django, React\\[2pt]
\end{tabular*}
\section{Experience}
\resumeSubHeadingListStart
\resumeSubheading{Backend Engineer}{2022 -- Present}{Acme Corp}{Bengaluru}
\resumeItemListStart
\resumeItem{Reduced API latency by 45\% by adding a Redis cache layer.}
\resumeItem{Built CI/CD pipelines across 12 microservices.}
\resumeItemListEnd
\resumeSubHeadingListEnd
\section{Education}
\resumeSubHeadingListStart
\resumeSubheading{B.Tech, Computer Science}{2016 -- 2020}{IIT Madras}{Chennai}
\resumeSubHeadingListEnd
\end{document}
"""

latex = t["preamble"] + "\n" + BODY

print(f"POST {API}/resume/compile  ({len(latex)} chars of LaTeX)")

t0 = time.time()
r = httpx.post(
    f"{API}/resume/compile",
    json={"latex_source": latex},
    headers=AUTH,
    timeout=300,
)
elapsed = time.time() - t0

print(f"  status      : {r.status_code}")
print(f"  elapsed     : {elapsed:.2f}s")
print(f"  engine      : {r.headers.get('X-Compile-Engine')}")
print(f"  attempts    : {r.headers.get('X-Compile-Attempts')}")
print(f"  content-type: {r.headers.get('content-type')}")

if r.status_code != 200:
    print("\nFAILED:")
    print(r.text[:2500])
    sys.exit(1)

out = Path(__file__).parent / "live_output.pdf"
out.write_bytes(r.content)

print(f"  pdf bytes   : {len(r.content)}")
print(f"  pdf magic   : {r.content[:5]!r}")

assert r.content[:4] == b"%PDF", "not a PDF!"
assert r.headers.get("X-Compile-Engine") == "pdflatex", \
    f"expected the local pdflatex engine, got {r.headers.get('X-Compile-Engine')}"

import pdfplumber
with pdfplumber.open(out) as pdf:
    print(f"  pages       : {len(pdf.pages)}")
    print("  --- extracted text ---")
    for line in (pdf.pages[0].extract_text() or "").splitlines()[:12]:
        print("   ", line)

print(f"\nOK - PDF written to {out}")
