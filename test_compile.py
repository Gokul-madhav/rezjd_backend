"""
Smoke test for the LaTeX -> PDF compile pipeline.
Run:  python test_compile.py

The compile endpoint now requires authentication; this script overrides the
auth dependency with a synthetic user so the local pipeline can be exercised
without Firebase credentials. It never runs against a real deployment.
"""
import os
import sys
import time

# Use the in-memory store so this script never touches production data.
os.environ.setdefault("REZJD_STORE", "memory")

try:  # Windows consoles default to cp1252 and choke on the check marks below.
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover - non-Windows / already configured
    pass

from fastapi.testclient import TestClient

import main
from app.auth import AuthUser, get_current_user
from app.services.templates import get_template

main.app.dependency_overrides[get_current_user] = lambda: AuthUser(
    uid="local-smoke-test", email="smoke@example.com"
)
client = TestClient(main.app)

# Build a realistic resume from template 1's preamble
tmpl = get_template("professional")

BODY = r"""
\begin{document}
\begin{center}
{\Large \textbf{Jane Doe}}\\[3pt]
\small Bengaluru, India \;$\cdot$\; +91 98765 43210 \;$\cdot$\; \href{mailto:jane@example.com}{jane@example.com} \;$\cdot$\; \href{https://linkedin.com/in/jane}{LinkedIn}
\end{center}\vspace{-8pt}

\section{Summary}
\small{Backend engineer with 4 years of experience building Python and FastAPI services.}
\vspace{2pt}

\section{Skills}
\vspace{3pt}
\begin{tabular*}{\textwidth}{@{}l@{\hspace{2em}}l@{}}
\small\textbf{Languages} & \small Python, Go, SQL\\
\small\textbf{Frameworks} & \small FastAPI, Django, React\\[2pt]
\end{tabular*}\vspace{2pt}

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

latex = tmpl["preamble"] + "\n" + BODY

print("=" * 60)
print("LaTeX source:", len(latex), "chars")
print("=" * 60)

t0 = time.time()
resp = client.post("/resume/compile", json={"latex_source": latex})
elapsed = time.time() - t0

print(f"status      : {resp.status_code}")
print(f"elapsed     : {elapsed:.1f}s")
print(f"engine      : {resp.headers.get('X-Compile-Engine')}")
print(f"attempts    : {resp.headers.get('X-Compile-Attempts')}")
print(f"content-type: {resp.headers.get('content-type')}")

if resp.status_code == 200:
    body = resp.content
    print(f"pdf bytes   : {len(body)}")
    print(f"pdf magic   : {body[:5]!r}")
    assert body[:4] == b"%PDF", "Not a PDF!"
    with open("test_output.pdf", "wb") as f:
        f.write(body)
    print("\n✅ PDF written to test_output.pdf")
    sys.exit(0)

print("\n❌ COMPILE FAILED")
print(resp.json().get("detail", resp.text)[:3000])
sys.exit(1)
