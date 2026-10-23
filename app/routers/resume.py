import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app import config
from app.auth import AuthUser, get_current_user
from app.models import (
    CompileResumeRequest,
    GenerateResumeRequest,
    GenerateResumeResponse,
)
from app.rate_limit import user_rate_limit
from app.services.gpt_service import (
    calculate_updated_scores,
    generate_latex_resume,
    repair_latex,
)
from app.services.latex_compiler import compile_latex
from app.services.templates import list_templates

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/resume", tags=["resume"])


@router.get("/templates")
def get_templates():
    """Return list of all available resume templates (public metadata)."""
    return list_templates()


@router.post(
    "/generate",
    response_model=GenerateResumeResponse,
    dependencies=[Depends(user_rate_limit("gpt", config.RATE_LIMIT_GPT_PER_MINUTE))],
)
async def generate_resume(
    payload: GenerateResumeRequest,
    user: AuthUser = Depends(get_current_user),
):
    """
    Generate LaTeX source + updated ATS/match scores in parallel.

    Authenticated and rate-limited; not billed (analysis is the billable step).
    """
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is empty.")

    try:
        latex_task = asyncio.to_thread(
            generate_latex_resume,
            payload.resume_text,
            payload.accepted_suggestions,
            payload.template_id,
            payload.target_pages,
        )
        scores_task = asyncio.to_thread(
            calculate_updated_scores,
            payload.resume_text,
            payload.jd_text,
            payload.accepted_suggestions,
        )
        latex, scores = await asyncio.gather(latex_task, scores_task)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Resume generation failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Resume generation is temporarily unavailable.",
        )

    return GenerateResumeResponse(
        latex_source=latex,
        updated_ats_score=scores["updated_ats_score"],
        updated_match_score=scores["updated_match_score"],
    )


@router.post(
    "/compile",
    dependencies=[Depends(user_rate_limit("compile", config.RATE_LIMIT_COMPILE_PER_MINUTE))],
)
async def compile_resume(
    payload: CompileResumeRequest,
    user: AuthUser = Depends(get_current_user),
):
    """
    Compile LaTeX source into a PDF.

    Compilation runs in an isolated temporary directory with a wall-clock
    timeout and output-size cap.  Client-facing errors are sanitized; full
    diagnostics go to the server log only.
    """
    source = (payload.latex_source or "").strip()
    if not source:
        raise HTTPException(status_code=400, detail="latex_source is empty.")
    if "\\begin{document}" not in source:
        raise HTTPException(
            status_code=422,
            detail="Invalid LaTeX: missing \\begin{document}.",
        )

    try:
        result = await compile_latex(source, repair_latex)
    except Exception:
        logger.exception("LaTeX compilation crashed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="PDF compilation is temporarily unavailable.",
        )

    if not result.success:
        logger.info(
            "LaTeX compile failed on %s after %s attempt(s): %s",
            result.engine,
            result.attempts,
            (result.validation_errors or result.error_log or "")[:2000],
        )
        raise HTTPException(
            status_code=422,
            detail=f"LaTeX compilation failed on {result.engine}. Please check the document and try again.",
        )

    return Response(
        content=result.pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="resume.pdf"',
            "X-Compile-Engine": result.engine,
            "X-Compile-Attempts": str(result.attempts),
        },
    )
