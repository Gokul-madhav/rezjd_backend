import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app import config
from app.ai.engine import AIContext
from app.ai_access import require_paid_step
from app.auth import AuthUser, get_current_user
from app.deps import get_optional_db, get_or_create_db_user, get_store_dep
from app.models import (
    CompileResumeRequest,
    GenerateResumeRequest,
    GenerateResumeResponse,
)
from app.rate_limit import user_rate_limit
from app.services.career import (
    ResumeNotFoundError,
    VersionConflictError,
    persist_generated_resume,
)
from app.services.gpt_service import (
    calculate_updated_scores,
    generate_latex_resume,
    repair_latex,
    resume_integrity_warnings,
)
from app.services import page_fit
from app.services.latex_compiler import compile_latex
from app.services.store import AppStore
from app.services.suggestions import link_to_version
from app.services.templates import list_templates

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/resume", tags=["resume"])


@router.get("/templates")
def get_templates():
    """Return list of all available resume templates (public metadata)."""
    return list_templates()


def _save_generation(
    db: Optional[Session], user: AuthUser, payload: GenerateResumeRequest, latex: str, scores: dict
) -> tuple[dict, Optional[str]]:
    """Record a generation in the Resume Library. Returns (saved ids, warning)."""
    persisted: dict = {}
    warning: Optional[str] = None
    if db is None:
        warning = (
            "Career Workspace storage is not configured, so this resume was not "
            "added to your Resume Library. Your generated resume is unaffected."
        )
    else:
        try:
            db_user = get_or_create_db_user(db, user)
            persisted = persist_generated_resume(
                db,
                db_user,
                resume_id=payload.resume_id,
                title=payload.resume_title,
                target_role=payload.target_role,
                target_company=payload.target_company,
                source_resume_filename=payload.source_resume_filename,
                job_description=payload.jd_text,
                template_id=payload.template_id,
                latex_source=latex,
                ats_score=scores["updated_ats_score"],
                job_match_score=scores["updated_match_score"],
                target_pages=payload.target_pages,
            )
            if payload.operation_id:
                try:
                    link_to_version(
                        db, db_user, payload.operation_id,
                        persisted.get("resume_id"), persisted.get("resume_version_id"),
                    )
                except Exception:
                    db.rollback()
                    logger.debug("Could not link suggestions to the new version", exc_info=True)
        except ResumeNotFoundError:
            db.rollback()
            warning = (
                "The selected Resume Library record was not found, so this "
                "generation was not saved. Your generated resume is unaffected."
            )
        except VersionConflictError:
            db.rollback()
            logger.warning("Resume version allocation conflicted repeatedly")
            warning = (
                "This generation could not be assigned a version number and was "
                "not saved to the Resume Library. Your generated resume is unaffected."
            )
        except Exception:
            db.rollback()
            logger.exception("Could not persist generated resume metadata")
            warning = (
                "Resume generated successfully, but it could not be saved to your "
                "Resume Library. Your LaTeX and PDF are unaffected; do not regenerate."
            )
    return persisted, warning


@router.post(
    "/generate",
    response_model=GenerateResumeResponse,
    dependencies=[Depends(user_rate_limit("gpt", config.RATE_LIMIT_GPT_PER_MINUTE))],
)
async def generate_resume(
    payload: GenerateResumeRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
    db: Optional[Session] = Depends(get_optional_db),
):
    """
    Generate LaTeX source + updated ATS/match scores in parallel.

    Not billed on its own: it is part of the paid analysis named by
    ``operation_id``, which must have been run on the same documents.

    When PostgreSQL is configured, a successful generation is also recorded in
    the Resume Library.  Persistence is deliberately best-effort: a database
    outage must not turn a successful generation into an error or cause the
    client to repeat an AI call.
    """
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is empty.")
    await require_paid_step(
        store, user.uid, payload.operation_id, "generate", payload.resume_text, payload.jd_text
    )

    # Only suggestions the user approved enter the resume. The list is the
    # client's accepted set; anything still marked rejected or awaiting
    # clarification is dropped here as a second line of defence.
    approved = [
        s for s in payload.accepted_suggestions
        if s.status not in ("rejected", "needs_clarification")
    ]
    ctx = AIContext(uid=user.uid, workflow_id=payload.operation_id)
    try:
        latex_task = asyncio.to_thread(
            generate_latex_resume,
            payload.resume_text,
            approved,
            payload.template_id,
            payload.target_pages,
            ctx,
        )
        scores_task = asyncio.to_thread(
            calculate_updated_scores,
            payload.resume_text,
            payload.jd_text,
            approved,
            payload.analysis_breakdown,
            ctx,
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

    persisted, warning = await asyncio.to_thread(
        _save_generation, db, user, payload, latex, scores
    )

    try:
        integrity = resume_integrity_warnings(latex, payload.resume_text, approved)
    except Exception:
        logger.debug("Integrity check failed", exc_info=True)
        integrity = []

    return GenerateResumeResponse(
        integrity_warnings=integrity,
        latex_source=latex,
        updated_ats_score=scores["updated_ats_score"],
        updated_match_score=scores["updated_match_score"],
        newly_covered=scores.get("newly_covered", []),
        still_missing=scores.get("still_missing", []),
        resume_id=persisted.get("resume_id"),
        resume_version_id=persisted.get("resume_version_id"),
        version_number=persisted.get("version_number"),
        persistence_warning=warning,
    )


@router.post(
    "/compile",
    dependencies=[Depends(user_rate_limit("compile", config.RATE_LIMIT_COMPILE_PER_MINUTE))],
)
async def compile_resume(
    payload: CompileResumeRequest,
    user: AuthUser = Depends(get_current_user),
    store: AppStore = Depends(get_store_dep),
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

    async def limited_repair(error_log: str, broken_source: str) -> str:
        # Over the daily limit this raises, and the compiler reports the
        # original LaTeX error instead of calling the model.
        await asyncio.to_thread(store.use_latex_repair, user.uid)
        return await repair_latex(error_log, broken_source)

    try:
        result = await compile_latex(source, limited_repair)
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
            **({"X-Resume-Small-Text": f"{result.layout.body_pt:g}"}
               if result.layout and 0 < result.layout.body_pt < page_fit.READABLE_PT else {}),
            "X-Compile-Attempts": str(result.attempts),
        },
    )
