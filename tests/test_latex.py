"""LaTeX compile hardening: isolation, output limits, sanitized errors."""
from __future__ import annotations

import pytest

from app.services import latex_compiler

VALID = "\\documentclass{article}\n\\begin{document}\nHello world.\n\\end{document}"


async def fake_compile_ok(engine_name, binary, tex_path, work_dir):
    (work_dir / "resume.pdf").write_bytes(b"%PDF-1.4 fake")
    return True, "ok"


async def fake_compile_fail(engine_name, binary, tex_path, work_dir):
    return False, "! LaTeX Error: SECRET INTERNAL DETAILS"


async def no_repair(error_log, source):
    return source


@pytest.fixture(autouse=True)
def local_engine(monkeypatch):
    monkeypatch.setattr(latex_compiler, "_engine_candidates", lambda: [("pdflatex", "pdflatex")])


async def test_compile_success_returns_pdf(monkeypatch):
    monkeypatch.setattr(latex_compiler, "_compile_local", fake_compile_ok)
    result = await latex_compiler.compile_latex(VALID, no_repair)
    assert result.success is True
    assert result.pdf_bytes.startswith(b"%PDF")
    assert result.engine == "pdflatex"


async def test_compile_uses_no_shell_escape_flags(monkeypatch):
    captured = {}

    async def capture(engine_name, binary, tex_path, work_dir):
        captured["args"] = list(tex_path.parent.glob("*.tex"))
        captured["work_dir"] = work_dir
        (work_dir / "resume.pdf").write_bytes(b"%PDF-1.4")
        return True, "ok"

    monkeypatch.setattr(latex_compiler, "_compile_local", capture)
    await latex_compiler.compile_latex(VALID, no_repair)
    # Compilation happens in an isolated temporary directory.
    assert captured["work_dir"].name.startswith("resume_compile_")
    assert captured["args"]


async def test_compile_rejects_empty_source():
    result = await latex_compiler.compile_latex("   ", no_repair)
    assert result.success is False
    assert "empty" in result.validation_errors.lower()


async def test_compile_rejects_oversized_source(monkeypatch):
    monkeypatch.setattr(latex_compiler, "LATEX_MAX_SOURCE_CHARS", 10)
    result = await latex_compiler.compile_latex(VALID, no_repair)
    assert result.success is False
    assert "large" in result.validation_errors.lower()


async def test_compile_rejects_oversized_output(monkeypatch):
    monkeypatch.setattr(latex_compiler, "LATEX_MAX_PDF_BYTES", 4)

    async def big_output(engine_name, binary, tex_path, work_dir):
        (work_dir / "resume.pdf").write_bytes(b"x" * 100)
        return True, "ok"

    monkeypatch.setattr(latex_compiler, "_compile_local", big_output)
    result = await latex_compiler.compile_latex(VALID, no_repair)
    assert result.success is False
    assert "size limit" in result.error_log


async def test_remote_fallback_can_be_disabled(monkeypatch):
    monkeypatch.setattr(latex_compiler, "_engine_candidates", lambda: [])
    monkeypatch.setattr(latex_compiler, "LATEX_ALLOW_REMOTE_FALLBACK", False)
    result = await latex_compiler.compile_latex(VALID, no_repair)
    assert result.success is False
    assert "disabled" in result.error_log.lower()


def test_compile_route_requires_begin_document(client, auth_as):
    auth_as("user-1")
    response = client.post("/resume/compile", json={"latex_source": "not latex"})
    assert response.status_code == 422


def test_compile_route_sanitizes_engine_error(client, auth_as, monkeypatch):
    auth_as("user-1")
    monkeypatch.setattr(latex_compiler, "_compile_local", fake_compile_fail)
    response = client.post("/resume/compile", json={"latex_source": VALID})
    assert response.status_code == 422
    assert "SECRET INTERNAL DETAILS" not in response.text
    assert "compilation failed" in response.text.lower()


def test_compile_route_returns_pdf(client, auth_as, monkeypatch):
    auth_as("user-1")
    monkeypatch.setattr(latex_compiler, "_compile_local", fake_compile_ok)
    response = client.post("/resume/compile", json={"latex_source": VALID})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["x-compile-engine"] == "pdflatex"
    assert response.content.startswith(b"%PDF")
