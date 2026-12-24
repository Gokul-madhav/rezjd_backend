"""
LaTeX -> PDF compile pipeline with GPT repair loop.

Engine priority (configurable via LATEX_ENGINE, default "pdflatex"):
  1. pdflatex            — local TeX Live / MiKTeX on PATH
  2. xelatex / lualatex  — local, if installed
  3. tectonic            — backend/bin/tectonic.exe (self-contained, auto-fetches packages)
  4. TeXlive.net HTTP API — zero-install cloud fallback

If a local engine fails ONLY because a .sty package is missing, the pipeline
falls through to the next engine instead of asking GPT to "repair" it (GPT
cannot install packages). A genuine syntax error stays on the same engine and
goes through the GPT repair loop.

Repair loop:
  validate -> compile -> on error: GPT repair -> compile again  (MAX_RETRIES = 2)
"""
import asyncio
import io
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable, Awaitable

import httpx

from app.config import (
    LATEX_ALLOW_REMOTE_FALLBACK,
    LATEX_ENGINE,
    LATEX_MAX_PDF_BYTES,
    LATEX_MAX_RETRIES,
    LATEX_MAX_SOURCE_CHARS,
    LATEX_TIMEOUT_SECONDS,
    TEXLIVE_TIMEOUT_SECONDS,
)
from app.services.latex_validator import validate_latex, ValidationResult

logger = logging.getLogger(__name__)

MAX_RETRIES = LATEX_MAX_RETRIES

# TeXlive.net free compile API — accepts multipart .tex file, returns PDF bytes
TEXLIVE_API_URL = "https://texlive.net/cgi-bin/latexcgi"

# Path to bundled tectonic binary (place tectonic.exe here on Windows)
_BIN_DIR = Path(__file__).parent.parent.parent / "bin"
_TECTONIC_WIN  = _BIN_DIR / "tectonic.exe"
_TECTONIC_UNIX = _BIN_DIR / "tectonic"

# Local engines we know how to drive. pdflatex is the default preference.
_KNOWN_ENGINES = ("pdflatex", "xelatex", "lualatex")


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
def _engine_candidates() -> list[tuple[str, str]]:
    """
    Returns an ordered list of (engine_name, binary_path) for every engine that
    is actually installed on this machine.

    Order: LATEX_ENGINE first, then the remaining known engines, then the
    bundled tectonic binary (self-contained, downloads missing packages).
    """
    preferred = [LATEX_ENGINE] if LATEX_ENGINE in _KNOWN_ENGINES else []
    others = [e for e in _KNOWN_ENGINES if e not in preferred]

    candidates: list[tuple[str, str]] = []
    for name in preferred + others:
        path = shutil.which(name)
        if path:
            candidates.append((name, path))

    # Bundled tectonic — always a candidate, it self-heals missing packages.
    for p in (_TECTONIC_WIN, _TECTONIC_UNIX):
        if p.exists():
            candidates.append(("tectonic", str(p)))

    return candidates


# ---------------------------------------------------------------------------
# Source preprocessing
# ---------------------------------------------------------------------------
_INPUTENC_RE = re.compile(r"\\usepackage\s*(\[[^\]]*\])?\s*\{inputenc\}", re.IGNORECASE)


def _ensure_utf8(source: str) -> str:
    """
    pdflatex on older TeX distributions needs an explicit inputenc for UTF-8
    content (em dashes, bullets, accented names). Inject it when missing.

    XeLaTeX / LuaLaTeX and fontspec-based documents handle UTF-8 natively, so
    they are left untouched.
    """
    if "fontspec" in source or _INPUTENC_RE.search(source):
        return source

    m = re.search(r"\\documentclass(\[[^\]]*\])?\{[^}]*\}", source)
    if not m:
        return source

    return source[: m.end()] + "\n\\usepackage[utf8]{inputenc}" + source[m.end():]


# ---------------------------------------------------------------------------
# Error inspection
# ---------------------------------------------------------------------------
_MISSING_PKG_RE = re.compile(
    r"(File\s+[`'\"]?[\w\-\.]+\.sty[`'\"]?\s+not found"
    r"|can'?t find the file"
    r"|cannot find the file"
    r"|Package\s+[\w\-]+\s+Error:\s+File)",
    re.IGNORECASE,
)


def _is_missing_package_error(log: str) -> bool:
    """True when the failure is 'this engine does not have the .sty package'."""
    return bool(_MISSING_PKG_RE.search(log or ""))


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


# ---------------------------------------------------------------------------
# Local compile (pdflatex / xelatex / lualatex / tectonic)
# ---------------------------------------------------------------------------
async def _compile_local(
    engine_name: str,
    binary: str,
    tex_path: Path,
    work_dir: Path,
) -> tuple[bool, str]:
    """Run the local engine. Returns (success, log_text).

    The process is launched without a shell, in an isolated working directory,
    with shell-escape explicitly disabled, and killed if it exceeds the
    configured wall-clock timeout.
    """

    if engine_name == "tectonic":
        # Tectonic compiles in one pass, outputs to same dir as .tex
        cmd = [binary, "--outdir", str(work_dir), str(tex_path)]
        passes = 1
    else:
        # pdflatex/xelatex/lualatex need two passes for references
        cmd = [
            binary,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            "-no-shell-escape",
            f"-output-directory={work_dir}",
            str(tex_path),
        ]
        passes = 2

    last_log = ""
    for _ in range(passes):
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(work_dir),
            )
        except OSError as exc:
            return False, f"Could not start {engine_name}: {exc}"

        try:
            stdout, _ = await asyncio.wait_for(
                proc.communicate(), timeout=LATEX_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            return False, f"{engine_name} timed out after {LATEX_TIMEOUT_SECONDS}s."

        last_log = stdout.decode("utf-8", errors="replace")[-20_000:]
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

    The remote fallback is optional and observable: it is skipped entirely when
    ``LATEX_ALLOW_REMOTE_FALLBACK`` is false, and every attempt is logged.
    """
    logger.info("Compiling via remote texlive.net fallback")
    files = {
        "filecontents[]": ("document.tex", latex_source.encode("utf-8"), "text/plain"),
        "filename[]":     (None, "document.tex"),
        "engine":         (None, LATEX_ENGINE if LATEX_ENGINE in _KNOWN_ENGINES else "pdflatex"),
        "return":         (None, "pdf"),
    }
    try:
        # The API answers with a redirect to the compiled result — follow it.
        async with httpx.AsyncClient(
            timeout=TEXLIVE_TIMEOUT_SECONDS, follow_redirects=True
        ) as client:
            resp = await client.post(TEXLIVE_API_URL, files=files)

        content_type = resp.headers.get("content-type", "")
        if resp.status_code == 200 and content_type.startswith("application/pdf"):
            if len(resp.content) > LATEX_MAX_PDF_BYTES:
                return False, b"", "Remote compiler returned an oversized PDF."
            return True, resp.content, ""

        # API returned an error page (or the compile log) instead of a PDF
        error_text = resp.text[:3000] or f"HTTP {resp.status_code} ({content_type})"
        return False, b"", error_text

    except httpx.TimeoutException:
        return False, b"", f"TeXlive.net API request timed out (>{TEXLIVE_TIMEOUT_SECONDS}s)."
    except Exception as exc:
        logger.warning("Remote LaTeX compile failed (%s)", type(exc).__name__)
        return False, b"", "Remote compiler is unavailable."


# ---------------------------------------------------------------------------
# Repair loops (one per engine family)
# ---------------------------------------------------------------------------
async def _safe_repair(
    repair_fn: Callable[[str, str], Awaitable[str]],
    error_text: str,
    source: str,
) -> Optional[str]:
    """
    Run the GPT repair agent. Returns the fixed source, or None if the repair
    itself failed (e.g. no OpenAI key configured) — in that case we keep the
    original error instead of masking it with a 500.
    """
    try:
        repaired = await repair_fn(error_text, source)
        return repaired or None
    except Exception:
        return None


async def _compile_with_engine(
    engine_name: str,
    binary: str,
    source: str,
    repair_fn: Callable[[str, str], Awaitable[str]],
) -> CompileResult:
    """validate -> compile -> GPT repair -> retry, against one local engine."""
    current_source = source
    last_log = ""

    for attempt in range(1, MAX_RETRIES + 2):          # 1 .. MAX_RETRIES+1

        # ── Static validation ──────────────────────────────────────────────
        vr: ValidationResult = validate_latex(current_source)
        if not vr.valid:
            if attempt <= MAX_RETRIES:
                repaired = await _safe_repair(repair_fn, vr.as_text(), current_source)
                if repaired is None:
                    return CompileResult(
                        success=False,
                        validation_errors=vr.as_text(),
                        attempts=attempt,
                        engine=engine_name,
                    )
                current_source = repaired
                continue
            return CompileResult(
                success=False,
                validation_errors=vr.as_text(),
                attempts=attempt,
                engine=engine_name,
            )

        # ── Compile ────────────────────────────────────────────────────────
        with tempfile.TemporaryDirectory(prefix="resume_compile_") as tmp:
            work = Path(tmp)
            tex_file = work / "resume.tex"
            tex_file.write_text(current_source, encoding="utf-8")

            success, log = await _compile_local(engine_name, binary, tex_file, work)
            last_log = log

            if success:
                pdf_path = work / "resume.pdf"
                if pdf_path.exists():
                    if pdf_path.stat().st_size > LATEX_MAX_PDF_BYTES:
                        return CompileResult(
                            success=False,
                            error_log="Generated PDF exceeded the size limit.",
                            attempts=attempt,
                            engine=engine_name,
                        )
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
            repaired = await _safe_repair(repair_fn, error_summary, current_source)
            if repaired is None:
                # Repair agent unavailable — surface the real compile error.
                break
            current_source = repaired

    return CompileResult(
        success=False,
        error_log=_parse_error_log(last_log) if last_log else "Compilation failed.",
        attempts=MAX_RETRIES + 1,
        engine=engine_name,
    )


async def _compile_with_texlive(
    source: str,
    repair_fn: Callable[[str, str], Awaitable[str]],
) -> CompileResult:
    """validate -> compile via texlive.net -> GPT repair -> retry."""
    if not LATEX_ALLOW_REMOTE_FALLBACK:
        logger.info("Remote LaTeX fallback is disabled by configuration")
        return CompileResult(
            success=False,
            error_log="Remote compilation is disabled and no local engine succeeded.",
            engine="texlive.net",
        )

    current_source = source
    last_error = ""

    for attempt in range(1, MAX_RETRIES + 2):

        vr: ValidationResult = validate_latex(current_source)
        if not vr.valid:
            if attempt <= MAX_RETRIES:
                repaired = await _safe_repair(repair_fn, vr.as_text(), current_source)
                if repaired is None:
                    return CompileResult(
                        success=False,
                        validation_errors=vr.as_text(),
                        attempts=attempt,
                        engine="texlive.net",
                    )
                current_source = repaired
                continue
            return CompileResult(
                success=False,
                validation_errors=vr.as_text(),
                attempts=attempt,
                engine="texlive.net",
            )

        ok, pdf_bytes, error_text = await _compile_texlive_net(current_source)
        if ok:
            return CompileResult(
                success=True,
                pdf_bytes=pdf_bytes,
                attempts=attempt,
                engine="texlive.net",
            )

        last_error = error_text
        if attempt <= MAX_RETRIES:
            repaired = await _safe_repair(repair_fn, error_text[:2000], current_source)
            if repaired is None:
                break
            current_source = repaired

    return CompileResult(
        success=False,
        error_log=last_error[:3000] if last_error else "Compilation failed.",
        attempts=MAX_RETRIES + 1,
        engine="texlive.net",
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
ONE_PAGE_MARK = "% rezjd: fit on 1 page"

# Tighter layouts tried in order when a one-page resume runs over. Text and
# content never change, and the smallest body size stays readable (8.6pt).
_TIGHTER = (
    r"\linespread{0.94}\addtolength{\textheight}{0.35in}\addtolength{\topmargin}{-0.1in}",
    r"\linespread{0.92}\addtolength{\textheight}{0.45in}\addtolength{\topmargin}{-0.15in}"
    r"\AtBeginDocument{\renewcommand{\small}{\fontsize{8.6}{10}\selectfont}}",
)


def _page_count(pdf_bytes: bytes) -> int:
    import pdfplumber

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            return len(pdf.pages)
    except Exception:
        return 0


async def compile_latex(
    latex_source: str,
    repair_fn: Callable[[str, str], Awaitable[str]],
) -> CompileResult:
    """Compile, then tighten the spacing of a one-page resume that runs over."""
    result = await _compile_pipeline(latex_source, repair_fn)
    if not result.success or result.attempts > 1 or ONE_PAGE_MARK not in latex_source:
        return result
    if await asyncio.to_thread(_page_count, result.pdf_bytes) <= 1:
        return result

    async def no_repair(_error: str, _source: str) -> str:
        return ""

    for tighter in _TIGHTER:
        source = latex_source.replace("\\begin{document}", tighter + "\n\\begin{document}", 1)
        fitted = await _compile_pipeline(source, no_repair)
        if fitted.success and await asyncio.to_thread(_page_count, fitted.pdf_bytes) == 1:
            return fitted
    return result  # too much content for one page: keep the normal layout


async def _compile_pipeline(
    latex_source: str,
    repair_fn: Callable[[str, str], Awaitable[str]],
) -> CompileResult:
    """
    Full pipeline:
      1. Pick the best available engine (pdflatex first by default)
      2. Static validation
      3. Compile
      4. On a syntax error -> repair_fn(error, source) -> retry
      5. On a missing package -> fall through to the next engine
      6. If nothing local works -> texlive.net cloud fallback

    repair_fn receives (error_text, broken_latex) and returns fixed_latex.
    """
    if not isinstance(latex_source, str) or not latex_source.strip():
        return CompileResult(
            success=False,
            validation_errors="LaTeX source is empty.",
            engine="",
        )
    if len(latex_source) > LATEX_MAX_SOURCE_CHARS:
        return CompileResult(
            success=False,
            validation_errors="LaTeX source is too large.",
            engine="",
        )

    candidates = _engine_candidates()
    source = latex_source

    # pdflatex needs an explicit inputenc for UTF-8 content on older TeX distros.
    if candidates and candidates[0][0] == "pdflatex":
        source = _ensure_utf8(source)

    if not candidates:
        # No local engine at all -> straight to the cloud fallback.
        return await _compile_with_texlive(source, repair_fn)

    last_error = ""
    for engine_name, binary in candidates:
        result = await _compile_with_engine(engine_name, binary, source, repair_fn)
        if result.success:
            return result

        last_error = result.error_log or last_error

        # A missing package is not something GPT can fix -> try the next engine.
        if not _is_missing_package_error(result.error_log or ""):
            return result

    # Every local engine lacked a required package -> cloud fallback.
    cloud = await _compile_with_texlive(source, repair_fn)
    if cloud.success:
        return cloud

    return CompileResult(
        success=False,
        error_log=cloud.error_log or last_error,
        attempts=cloud.attempts,
        engine="texlive.net",
    )
