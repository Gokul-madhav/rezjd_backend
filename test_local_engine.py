"""
Validates the LOCAL engine path of the compile pipeline.

pdflatex is not installed on this machine, so we drop a mock `pdflatex.cmd`
onto PATH. That exercises the real code paths:
  - _engine_candidates() picking up pdflatex first
  - the pdflatex command line (flags, -output-directory, 2 passes)
  - locating the produced PDF and returning engine="pdflatex"
  - the missing-package fall-through to the next engine

Run:  python test_local_engine.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MOCK_DIR = Path(tempfile.gettempdir()) / "rezjd_mock_bin"
MOCK_PY = MOCK_DIR / "mock_pdflatex.py"

MINI_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]>>endobj\n"
    b"trailer<</Root 1 0 R>>\n"
    b"%%EOF\n"
)

MOCK_PY_SOURCE = '''
import sys, os, pathlib
args = sys.argv[1:]
outdir = None
for a in args:
    if a.startswith("-output-directory="):
        outdir = a.split("=", 1)[1]
mode = os.environ.get("MOCK_MODE", "ok")
if mode == "missing_pkg":
    sys.stderr.write("! LaTeX Error: File `fontawesome5.sty' not found.\\n")
    sys.exit(1)
if outdir is None:
    outdir = "."
pathlib.Path(outdir, "resume.pdf").write_bytes(__PDF_BYTES__)
sys.stdout.write("Output written on " + outdir + "/resume.pdf (1 page).\\n")
'''.replace("__PDF_BYTES__", repr(MINI_PDF))


def setup_mock(mode="ok"):
    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    MOCK_PY.write_text(MOCK_PY_SOURCE, encoding="utf-8")
    # Windows shim so shutil.which("pdflatex") resolves it
    cmd = MOCK_DIR / "pdflatex.cmd"
    cmd.write_text(
        '@echo off\r\npython "{}" %*\r\n'.format(MOCK_PY).replace("\n", "\r\n"),
        encoding="utf-8",
    )
    os.environ["PATH"] = str(MOCK_DIR) + os.pathsep + os.environ["PATH"]
    os.environ["MOCK_MODE"] = mode


def run():
    # The compile endpoint now requires authentication; use a synthetic user
    # and the in-memory store so this smoke test needs no Firebase credentials.
    os.environ.setdefault("REZJD_STORE", "memory")
    from fastapi.testclient import TestClient
    import main
    from app.auth import AuthUser, get_current_user
    from app.services.latex_compiler import _engine_candidates

    main.app.dependency_overrides[get_current_user] = lambda: AuthUser(
        uid="local-engine-test", email="engine@example.com"
    )
    client = TestClient(main.app)
    latex = (
        "\\documentclass{article}\n"
        "\\usepackage{xcolor}\n"
        "\\begin{document}\n"
        "Hello \\textcolor{red}{PDF}\n"
        "\\end{document}\n"
    )

    # ── Test A: mock pdflatex succeeds ──────────────────────────────────────
    setup_mock("ok")
    print("candidates:", _engine_candidates())
    resp = client.post("/resume/compile", json={"latex_source": latex})
    engine = resp.headers.get("X-Compile-Engine")
    print(f"[A] status={resp.status_code} engine={engine} bytes={len(resp.content)}")
    assert resp.status_code == 200, resp.text
    assert engine == "pdflatex", f"expected pdflatex, got {engine}"
    assert resp.content[:4] == b"%PDF"
    assert resp.headers.get("X-Compile-Attempts") == "1"
    print("[A] PASS - local pdflatex used, PDF returned")

    # ── Test B: mock pdflatex fails on a missing package ───────────────────
    # The pipeline must NOT ask GPT to fix a missing .sty — it must move on to
    # the next engine (real xelatex/lualatex/tectonic, else texlive.net).
    setup_mock("missing_pkg")
    resp = client.post("/resume/compile", json={"latex_source": latex})
    engine = resp.headers.get("X-Compile-Engine")
    print(f"[B] status={resp.status_code} engine={engine}")
    assert resp.status_code == 200, resp.text
    assert engine != "pdflatex", f"expected fall-through past pdflatex, got {engine}"
    assert engine in ("xelatex", "lualatex", "tectonic", "texlive.net"), \
        f"unexpected engine after fall-through: {engine}"
    print(f"[B] PASS - missing package fell through past pdflatex to '{engine}'")

    print("\nALL LOCAL-ENGINE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(run())
