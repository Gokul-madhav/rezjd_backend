"""
LaTeX → PDF compile pipeline with GPT repair loop.

Compiler strategy (tried in order):
  1. Tectonic  — backend/bin/tectonic.exe  (preferred, self-contained XeTeX engine)
  2. xelatex   — system PATH              (if TeX Live / MiKTeX is installed)
  3. pdflatex  — system PATH              (fallback TeX engine)
  4. TeXlive.net HTTP API                 (zero-install cloud fallback)

Repair loop:
  validate → compile → on error: GPT repair → compile again  (MAX_RETRIES = 2)
"""
import asyncio
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable, Awaitable

import httpx

from app.services.latex_validator import validate_latex, ValidationResult

MAX_RETRIES = 2

# TeXlive.net free compile API — accepts multipart .tex file, returns PDF bytes
TEXLIVE_API_URL = "https://texlive.net/cgi-bin/latexcgi"

# Path to bundled tectonic binary (place tectonic.exe here on Windows)
_BIN_DIR = Path(__file__).parent.parent.parent / "bin"
_TECTONIC_WIN  = _BIN_DIR / "tectonic.exe"
_TECTONIC_UNIX = _BIN_DIR / "tectonic"


@dataclass
class CompileResult:
    success: bool
    pdf_bytes: Optional[bytes] = None
    error_log: Optional[str] = None
    validation_errors: Optional[str] = None
    attempts: int = 0
    engine: str = ""


# ---------------------------------------------------------------------------
# Engine detection
# ---------------------------------------------------------------------------
def _find_engine() -> Optional[tuple[str, str]]:
    """
    Returns (engine_name, binary_path) for the first available engine, or None.
    Priority: tectonic (bundled) > tectonic (PATH) > xelatex > pdflatex
    """
    # Bundled tectonic
    for p in (_TECTONIC_WIN, _TECTONIC_UNIX):
        if p.exists():
            return ("tectonic", str(p))

    # System PATH
    for name in ("tectonic", "xelatex", "pdflatex"):
        path = shutil.which(name)
        if path:
            return (name, path)

    return None


# ---------------------------------------------------------------------------
# Local compile (tectonic / xelatex / pdflatex)
# ---------------------------------------------------------------------------
def _parse_error_log(log: str) -> str:
    """Extract the most relevant error lines from a TeX log."""
    lines = log.splitlines()
    errors = []
    for i, line in enumerate(lines):
        if (line.startswith("!")
                or "Error" in line
                or "Undefined control sequence" in line
                or "LaTeX Error" in line):
            block = lines[i: i + 6]
            errors.append("\n".join(block))
    return "\n---\n".join(errors) if errors else log[-3000:]


async def _compile_local(
    engine_name: str,
    binary: str,
    tex_path: Path,
    work_dir: Path,
) -> tuple[bool, str]:
    """Run the local engine. Returns (success, log_text)."""

    if engine_name == "tectonic":
        # Tectonic compiles in one pass, outputs to same dir as .tex
        cmd = [binary, "--outdir", str(work_dir), str(tex_path)]
        passes = 1
    else:
        # xelatex / pdflatex need two passes for references
        cmd = [
            binary,
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={work_dir}",
            str(tex_path),
        ]
        passes = 2

    last_log = ""
    for _ in range(passes):
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(work_dir),
        )
        stdout, _ = await proc.communicate()
        last_log = stdout.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            return False, last_log

    return True, last_log


# ---------------------------------------------------------------------------
# TeXlive.net HTTP API fallback
# ---------------------------------------------------------------------------
async def _compile_texlive_net(latex_source: str) -> tuple[bool, bytes, str]:
    """
    POST to texlive.net compile API.
    Returns (success, pdf_bytes_or_empty, error_text).
    """
    files = {
        "filecontents[]": ("document.tex", latex_source.encode("utf-8"), "text/plain"),
        "filename[]":     (None, "document.tex"),
        "engine":         (None, "xelatex"),
        "return":         (None, "pdf"),
    }
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(TEXLIVE_API_URL, files=files)

        if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("application/pdf"):
            return True, resp.content, ""

        # API returned an error page
        error_text = resp.text[:3000]
        return False, b"", error_text

    except httpx.TimeoutException:
        return False, b"", "TeXlive.net API request timed out (>120s)."
    except Exception as e:
        return False, b"", f"TeXlive.net API error: {e}"


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
async def compile_latex(
    latex_source: str,
    repair_fn: Callable[[str, str], Awaitable[str]],
) -> CompileResult:
    """
    Full pipeline:
      1. Static validation
      2. Compile (local engine or TeXlive.net)
      3. On failure → repair_fn(error, source) → retry  (up to MAX_RETRIES)

    repair_fn receives (error_text, broken_latex) and returns fixed_latex.
    """
    engine_info = _find_engine()
    use_api_fallback = engine_info is None
    engine_name = engine_info[0] if engine_info else "texlive.net"
    binary = engine_info[1] if engine_info else ""

    current_source = latex_source
    last_log = ""

    for attempt in range(1, MAX_RETRIES + 2):          # 1 .. MAX_RETRIES+1

        # ── Static validation ──────────────────────────────────────────────
        vr: ValidationResult = validate_latex(current_source)
        if not vr.valid:
            if attempt <= MAX_RETRIES:
                current_source = await repair_fn(vr.as_text(), current_source)
                continue
            return CompileResult(
                success=False,
                validation_errors=vr.as_text(),
                attempts=attempt,
                engine=engine_name,
            )

        # ── Compile ────────────────────────────────────────────────────────
        if use_api_fallback:
            # No local engine — use TeXlive.net
            success, pdf_bytes, error_text = await _compile_texlive_net(current_source)
            if success:
                return CompileResult(
                    success=True,
                    pdf_bytes=pdf_bytes,
                    attempts=attempt,
                    engine="texlive.net",
                )
            last_log = error_text
            error_summary = error_text[:2000]

        else:
            # Local engine
            with tempfile.TemporaryDirectory(prefix="resume_compile_") as tmp:
                work = Path(tmp)
                tex_file = work / "resume.tex"
                tex_file.write_text(current_source, encoding="utf-8")

                success, log = await _compile_local(engine_name, binary, tex_file, work)
                last_log = log

                if success:
                    pdf_path = work / "resume.pdf"
                    if pdf_path.exists():
                        return CompileResult(
                            success=True,
                            pdf_bytes=pdf_path.read_bytes(),
                            attempts=attempt,
                            engine=engine_name,
                        )
                    return CompileResult(
                        success=False,
                        error_log="Engine reported success but no PDF was produced.",
                        attempts=attempt,
                        engine=engine_name,
                    )

                error_summary = _parse_error_log(log)

        # ── Repair and retry ───────────────────────────────────────────────
        if attempt <= MAX_RETRIES:
            current_source = await repair_fn(error_summary, current_source)
        else:
            break

    return CompileResult(
        success=False,
        error_log=_parse_error_log(last_log) if last_log else "Compilation failed.",
        attempts=MAX_RETRIES + 1,
        engine=engine_name,
    )
