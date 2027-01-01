"""Admin control centre: Prompt Studio, AI cost control, settings, overview.

Every route depends on ``require_admin`` (server-side allowlist or trusted
custom claim). Nothing here returns API keys, connection strings or user
resume content.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import case, distinct, func, select
from sqlalchemy.orm import Session

from app.ai import engine, pricing, prompts
from app.ai.engine import AIContext, AITaskError
from app.ai.workflows import BUILTIN_LABEL, WORKFLOWS, get_workflow, list_workflows
from app.auth import AuthUser, require_admin
from app.db.ai_models import (
    AdminAuditLog,
    AIPromptAssignment,
    AIPromptAuditLog,
    AIPromptTemplate,
    AIPromptTestRun,
    AIPromptVersion,
    AIUsageLog,
    SystemSetting,
)
from app.db.job_models import Job, JobIngestionRun, JobSource
from app.db.models import ResumeVersion, User
from app.deps import get_db
from app.rate_limit import user_rate_limit

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin-ai"])


def _money(value: Any) -> Optional[float]:
    return None if value is None else round(float(value), 6)


def _audit(db: Session, admin: AuthUser, action: str, target: Optional[str], detail: dict) -> None:
    db.add(AdminAuditLog(admin_uid=admin.uid, admin_email=admin.email, action=action,
                         target=target, detail=detail))


# ---------------------------------------------------------------------------
# Prompt Studio
# ---------------------------------------------------------------------------
def _version_out(version: AIPromptVersion, *, full: bool = True) -> dict[str, Any]:
    out = {
        "id": version.id,
        "version_number": version.version_number,
        "label": f"v{version.version_number}",
        "status": version.status,
        "model_config": version.model_config_json,
        "change_note": version.change_note,
        "created_by": version.created_by,
        "updated_by": version.updated_by,
        "created_at": version.created_at,
        "updated_at": version.updated_at,
    }
    if full:
        out.update(
            system_prompt=version.system_prompt,
            user_prompt_template=version.user_prompt_template,
            variables_schema=version.variables_schema,
            output_schema=version.output_schema,
        )
    return out


def _workflow_meta(key: str) -> dict[str, Any]:
    spec = get_workflow(key)
    return {
        "workflow_key": spec.key,
        "name": spec.name,
        "group": spec.group,
        "description": spec.description,
        "variables": [
            {"name": name, "required": name in spec.required, "max_chars": cap}
            for name, cap in spec.variables.items()
        ],
        "output_schema": spec.output_schema,
        "builtin_label": BUILTIN_LABEL,
        "default_model_config": spec.model_config,
    }


@router.get("/prompts")
def list_prompts(admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    """Every AI workflow with its active prompt version."""
    prompts.sync_registry(db, actor=admin.uid)
    templates = {t.workflow_key: t for t in db.scalars(select(AIPromptTemplate))}
    assignments = {a.workflow_key: a for a in db.scalars(select(AIPromptAssignment))}
    counts = dict(db.execute(
        select(AIPromptVersion.template_id, func.count()).group_by(AIPromptVersion.template_id)
    ).all())
    items = []
    for spec in list_workflows():
        template = templates.get(spec.key)
        assignment = assignments.get(spec.key)
        active = db.get(AIPromptVersion, assignment.active_version_id) if assignment else None
        items.append({
            **_workflow_meta(spec.key),
            "version_count": counts.get(template.id, 0) if template else 0,
            "active_version": _version_out(active, full=False) if active else None,
            "can_rollback": bool(assignment and assignment.previous_version_id),
            "assignment_updated_at": assignment.updated_at if assignment else None,
            "assignment_updated_by": assignment.updated_by if assignment else None,
        })
    return {"workflows": items, "allowed_models": sorted(engine.allowed_models(db))}


@router.get("/prompts/{workflow_key}")
def get_prompt(workflow_key: str, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    if workflow_key not in WORKFLOWS:
        raise HTTPException(status_code=404, detail="Unknown workflow.")
    try:
        template = prompts.get_template(db, workflow_key)
    except prompts.PromptNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    assignment = db.scalar(select(AIPromptAssignment).where(AIPromptAssignment.workflow_key == workflow_key))
    versions = sorted(template.versions, key=lambda v: v.version_number, reverse=True)
    return {
        **_workflow_meta(workflow_key),
        "active_version_id": assignment.active_version_id if assignment else None,
        "previous_version_id": assignment.previous_version_id if assignment else None,
        "versions": [_version_out(v) for v in versions],
        "allowed_models": sorted(engine.allowed_models(db)),
    }


class DraftCreate(BaseModel):
    # Copy this version as the starting point (otherwise the fields below).
    from_version_id: Optional[UUID] = None
    system_prompt: Optional[str] = Field(default=None, max_length=60_000)
    user_prompt_template: Optional[str] = Field(default=None, max_length=60_000)
    model_config_data: Optional[dict[str, Any]] = Field(default=None, alias="model_config")
    output_schema: Optional[dict[str, Any]] = None
    change_note: Optional[str] = Field(default=None, max_length=500)

    model_config = {"populate_by_name": True, "protected_namespaces": ()}


class DraftUpdate(BaseModel):
    system_prompt: Optional[str] = Field(default=None, max_length=60_000)
    user_prompt_template: Optional[str] = Field(default=None, max_length=60_000)
    model_config_data: Optional[dict[str, Any]] = Field(default=None, alias="model_config")
    output_schema: Optional[dict[str, Any]] = None
    change_note: Optional[str] = Field(default=None, max_length=500)

    model_config = {"populate_by_name": True, "protected_namespaces": ()}


def _load_version(db: Session, version_id: UUID) -> AIPromptVersion:
    try:
        return prompts.get_version(db, version_id)
    except prompts.PromptNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _validation_error(exc: prompts.PromptValidationError) -> HTTPException:
    return HTTPException(status_code=422, detail=exc.problems)


@router.post("/prompts/{workflow_key}/versions", status_code=201)
def create_prompt_draft(
    workflow_key: str, payload: DraftCreate,
    admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    """Create a new draft version. Published versions are never overwritten."""
    if workflow_key not in WORKFLOWS:
        raise HTTPException(status_code=404, detail="Unknown workflow.")
    base: Optional[AIPromptVersion] = None
    if payload.from_version_id:
        base = _load_version(db, payload.from_version_id)
        if base.template.workflow_key != workflow_key:
            raise HTTPException(status_code=422, detail="That version belongs to another workflow.")
    spec = get_workflow(workflow_key)
    try:
        version = prompts.create_draft(
            db, workflow_key,
            system_prompt=payload.system_prompt if payload.system_prompt is not None
            else (base.system_prompt if base else spec.system_prompt),
            user_prompt_template=payload.user_prompt_template if payload.user_prompt_template is not None
            else (base.user_prompt_template if base else spec.user_prompt_template),
            model_config=payload.model_config_data if payload.model_config_data is not None
            else (base.model_config_json if base else None),
            output_schema=payload.output_schema or (base.output_schema if base else None),
            change_note=payload.change_note, admin_uid=admin.uid, admin_email=admin.email,
        )
    except prompts.PromptNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _version_out(version)


@router.patch("/prompt-versions/{version_id}")
def update_prompt_draft(
    version_id: UUID, payload: DraftUpdate,
    admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    version = _load_version(db, version_id)
    data = payload.model_dump(exclude_unset=True, by_alias=True)
    try:
        version = prompts.update_draft(db, version, data=data, admin_uid=admin.uid, admin_email=admin.email)
    except prompts.PromptValidationError as exc:
        db.rollback()
        raise _validation_error(exc) from exc
    return _version_out(version)


@router.post("/prompt-versions/{version_id}/validate")
def validate_prompt_version(
    version_id: UUID, _: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
) -> dict:
    version = _load_version(db, version_id)
    try:
        prompts.validate_version(version, engine.allowed_models(db))
    except prompts.PromptValidationError as exc:
        return {"valid": False, "problems": exc.problems}
    return {"valid": True, "problems": []}


class PromptTestRequest(BaseModel):
    variables: dict[str, str] = Field(default_factory=dict)
    model: Optional[str] = Field(default=None, max_length=80)


@router.post(
    "/prompt-versions/{version_id}/test",
    dependencies=[Depends(user_rate_limit("prompt_test", 20))],
)
async def test_prompt_version(
    version_id: UUID, payload: PromptTestRequest,
    admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    """Run a version against admin-supplied test input. Never publishes it.

    Only variable names and sizes are stored with the test run - supply test
    data, not a real user's resume.
    """
    version = _load_version(db, version_id)
    workflow_key = version.template.workflow_key
    spec = get_workflow(workflow_key)
    allowed = engine.allowed_models(db)
    try:
        cleaned = prompts.validate_version(version, allowed)
    except prompts.PromptValidationError as exc:
        raise _validation_error(exc) from exc
    model = (payload.model or cleaned["model"]).strip()
    if model not in allowed:
        raise HTTPException(status_code=422, detail=[f"Model '{model}' is not in the allowed model list."])
    if any(len(str(v)) > 60_000 for v in payload.variables.values()):
        raise HTTPException(status_code=422, detail=["A test variable is too long."])

    resolved = prompts.ResolvedPrompt(
        workflow_key=workflow_key, label=f"v{version.version_number}",
        system_prompt=version.system_prompt, user_prompt_template=version.user_prompt_template,
        model_config=cleaned, version_id=version.id,
        output_schema=version.output_schema or spec.output_schema,
        source="database", variables=dict(spec.variables),
    )
    started = time.perf_counter()
    error: Optional[str] = None
    result = None
    try:
        result = await asyncio.to_thread(
            engine.run_task, workflow_key, dict(payload.variables),
            ctx=AIContext(uid=admin.uid, workflow_id=f"test-{version.id.hex[:12]}"),
            prompt=resolved, model_override=model, use_cache=False, record=False,
        )
    except AITaskError as exc:
        error = str(exc)[:1000]
    except HTTPException:
        raise
    except Exception as exc:  # provider/network failure
        logger.exception("Prompt test crashed")
        error = f"Test run failed ({type(exc).__name__})."
    duration_ms = int((time.perf_counter() - started) * 1000)

    run = AIPromptTestRun(
        prompt_version_id=version.id, model=model,
        input_meta={name: len(str(value)) for name, value in payload.variables.items()},
        input_tokens=result.usage.input_tokens if result else 0,
        output_tokens=result.usage.output_tokens if result else 0,
        estimated_cost_usd=result.estimated_cost_usd if result else None,
        duration_ms=result.duration_ms if result else duration_ms,
        success=result is not None, output_valid=result is not None,
        output_text=(result.text[:20_000] if result else None), error=error, created_by=admin.uid,
    )
    db.add(run)
    db.commit()
    if result is not None:
        prompts.mark_tested(db, version)
    return {
        "success": result is not None,
        "error": error,
        "model": model,
        "raw_output": result.text if result else None,
        "parsed_output": result.data if result else None,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "estimated_cost_usd": _money(run.estimated_cost_usd),
        "cost_is_estimate": True,
        "duration_ms": run.duration_ms,
        "version_status": version.status,
        "test_run_id": run.id,
    }


@router.get("/prompt-versions/{version_id}/test-runs")
def list_test_runs(
    version_id: UUID, limit: int = Query(default=20, ge=1, le=100),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    rows = db.scalars(
        select(AIPromptTestRun).where(AIPromptTestRun.prompt_version_id == version_id)
        .order_by(AIPromptTestRun.created_at.desc()).limit(limit)
    )
    return {"test_runs": [{
        "id": r.id, "model": r.model, "success": r.success, "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens, "estimated_cost_usd": _money(r.estimated_cost_usd),
        "duration_ms": r.duration_ms, "error": r.error, "created_at": r.created_at,
        "created_by": r.created_by, "input_meta": r.input_meta,
    } for r in rows]}


@router.post("/prompt-versions/{version_id}/activate")
def activate_prompt_version(
    version_id: UUID, admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
) -> dict:
    """Explicitly make this version the one its workflow uses."""
    version = _load_version(db, version_id)
    try:
        assignment = prompts.activate_version(
            db, version, admin_uid=admin.uid, admin_email=admin.email,
            allowed_models=engine.allowed_models(db),
        )
    except prompts.PromptValidationError as exc:
        db.rollback()
        raise _validation_error(exc) from exc
    return {"workflow_key": assignment.workflow_key, "active_version_id": assignment.active_version_id,
            "previous_version_id": assignment.previous_version_id}


class RollbackRequest(BaseModel):
    version_id: Optional[UUID] = None


@router.post("/prompts/{workflow_key}/rollback")
def rollback_prompt(
    workflow_key: str, payload: RollbackRequest,
    admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    """Restore the previously active version (or a named earlier version)."""
    try:
        assignment = prompts.rollback_assignment(
            db, workflow_key, admin_uid=admin.uid, admin_email=admin.email,
            target_version_id=payload.version_id,
        )
    except prompts.PromptNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except prompts.PromptValidationError as exc:
        db.rollback()
        raise _validation_error(exc) from exc
    return {"workflow_key": assignment.workflow_key, "active_version_id": assignment.active_version_id,
            "previous_version_id": assignment.previous_version_id}


@router.post("/prompt-versions/{version_id}/archive")
def archive_prompt_version(
    version_id: UUID, admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db)
) -> dict:
    version = _load_version(db, version_id)
    try:
        version = prompts.archive_version(db, version, admin_uid=admin.uid, admin_email=admin.email)
    except prompts.PromptValidationError as exc:
        db.rollback()
        raise _validation_error(exc) from exc
    return _version_out(version, full=False)


@router.get("/prompt-audit")
def prompt_audit(
    workflow_key: Optional[str] = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    stmt = select(AIPromptAuditLog).order_by(AIPromptAuditLog.created_at.desc()).limit(limit)
    if workflow_key:
        stmt = stmt.where(AIPromptAuditLog.workflow_key == workflow_key)
    return {"entries": [{
        "id": e.id, "admin_uid": e.admin_uid, "admin_email": e.admin_email, "action": e.action,
        "workflow_key": e.workflow_key, "prompt_version_id": e.prompt_version_id,
        "previous_version_id": e.previous_version_id, "new_version_id": e.new_version_id,
        "detail": e.detail, "created_at": e.created_at,
    } for e in db.scalars(stmt)]}


# ---------------------------------------------------------------------------
# AI cost control
# ---------------------------------------------------------------------------
def _since(days: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=days)


@router.get("/ai/usage/summary")
def ai_usage_summary(
    days: int = Query(default=30, ge=1, le=365),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    """Usage and ESTIMATED cost (tokens x configured list price), not invoices."""
    engine.get_settings(db)  # loads the admin price table
    since = _since(days)
    window = AIUsageLog.created_at >= since
    billable = case((AIUsageLog.cache_hit.is_(False), 1), else_=0)

    def agg(*group):
        return db.execute(
            select(
                *group,
                func.count().label("tasks"),
                func.sum(billable).label("model_calls"),
                func.sum(AIUsageLog.input_tokens).label("input_tokens"),
                func.sum(AIUsageLog.output_tokens).label("output_tokens"),
                func.sum(AIUsageLog.cached_tokens).label("cached_tokens"),
                func.sum(AIUsageLog.estimated_cost_usd).label("cost"),
                func.sum(case((AIUsageLog.success.is_(False), 1), else_=0)).label("failed"),
                func.sum(case((AIUsageLog.cache_hit.is_(True), 1), else_=0)).label("cache_hits"),
                func.avg(AIUsageLog.duration_ms).label("avg_ms"),
                func.sum(case((AIUsageLog.estimated_cost_usd.is_(None), 1), else_=0)).label("unpriced"),
            ).where(window).group_by(*group)
        ).all()

    def row_out(row, **extra) -> dict[str, Any]:
        tasks = int(row.tasks or 0)
        calls = int(row.model_calls or 0)
        return {
            **extra,
            "tasks": tasks,
            "model_calls": calls,
            "input_tokens": int(row.input_tokens or 0),
            "output_tokens": int(row.output_tokens or 0),
            "cached_tokens": int(row.cached_tokens or 0),
            "estimated_cost_usd": _money(row.cost or 0),
            "failed": int(row.failed or 0),
            "cache_hits": int(row.cache_hits or 0),
            "cache_hit_rate": round(int(row.cache_hits or 0) / tasks, 4) if tasks else 0.0,
            "avg_duration_ms": int(row.avg_ms or 0),
            "avg_input_tokens": int((row.input_tokens or 0) / calls) if calls else 0,
            "avg_output_tokens": int((row.output_tokens or 0) / calls) if calls else 0,
            "unpriced_tasks": int(row.unpriced or 0),
        }

    totals_rows = agg()
    totals = row_out(totals_rows[0]) if totals_rows else {}
    by_task = sorted(
        (row_out(r, task_type=r.task_type,
                 name=WORKFLOWS[r.task_type].name if r.task_type in WORKFLOWS else r.task_type)
         for r in agg(AIUsageLog.task_type)),
        key=lambda item: item["estimated_cost_usd"] or 0, reverse=True,
    )
    by_model = sorted(
        (row_out(r, model=r.model) for r in agg(AIUsageLog.model)),
        key=lambda item: item["model_calls"], reverse=True,
    )
    day = func.date(AIUsageLog.created_at)
    trend = [
        {"date": str(r[0]), "estimated_cost_usd": _money(r[1] or 0), "model_calls": int(r[2] or 0),
         "tasks": int(r[3] or 0)}
        for r in db.execute(
            select(day, func.sum(AIUsageLog.estimated_cost_usd), func.sum(billable), func.count())
            .where(window).group_by(day).order_by(day)
        )
    ]

    # Cost per resume: flows that reached LaTeX generation, summed by workflow_id.
    flows = select(AIUsageLog.workflow_id).where(
        window, AIUsageLog.task_type == "latex_generation", AIUsageLog.success.is_(True),
        AIUsageLog.workflow_id.is_not(None),
    ).distinct()
    per_flow = db.execute(
        select(func.count(distinct(AIUsageLog.workflow_id)), func.sum(AIUsageLog.estimated_cost_usd),
               func.sum(billable), func.sum(AIUsageLog.input_tokens), func.sum(AIUsageLog.output_tokens))
        .where(window, AIUsageLog.workflow_id.in_(flows))
    ).one()
    resumes = int(per_flow[0] or 0)
    per_resume = {
        "resumes": resumes,
        "avg_estimated_cost_usd": _money((per_flow[1] or Decimal(0)) / resumes) if resumes else None,
        "avg_model_calls": round(int(per_flow[2] or 0) / resumes, 2) if resumes else None,
        "avg_input_tokens": int((per_flow[3] or 0) / resumes) if resumes else None,
        "avg_output_tokens": int((per_flow[4] or 0) / resumes) if resumes else None,
    }
    return {
        "days": days,
        "cost_basis": "estimated: provider-reported tokens x configured list price (USD)",
        "totals": totals,
        "by_task": by_task,
        "by_model": by_model,
        "trend": trend,
        "per_resume": per_resume,
        "most_expensive_task": by_task[0]["task_type"] if by_task else None,
    }


@router.get("/ai/usage/recent")
def ai_usage_recent(
    limit: int = Query(default=50, ge=1, le=200),
    failed_only: bool = Query(default=False),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    stmt = select(AIUsageLog).order_by(AIUsageLog.created_at.desc()).limit(limit)
    if failed_only:
        stmt = stmt.where(AIUsageLog.success.is_(False))
    return {"entries": [{
        "id": u.id, "created_at": u.created_at, "task_type": u.task_type, "model": u.model,
        "prompt": u.prompt_version_label, "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens, "cached_tokens": u.cached_tokens,
        "estimated_cost_usd": _money(u.estimated_cost_usd), "duration_ms": u.duration_ms,
        "attempts": u.attempts, "success": u.success, "cache_hit": u.cache_hit,
        "error_class": u.error_class, "workflow_id": u.workflow_id,
    } for u in db.scalars(stmt)]}


@router.get("/ai/models")
def ai_models(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    """Allowed models, the price table and the model each workflow routes to."""
    settings = engine.get_settings(db)
    routing = []
    for spec in list_workflows():
        resolved = prompts.get_active_prompt(spec.key, db)
        cfg = resolved.model_config
        routing.append({
            "workflow_key": spec.key, "name": spec.name, "prompt": resolved.label,
            "source": resolved.source, "model": cfg.get("model"),
            "fallback_model": cfg.get("fallback_model"),
            "max_output_tokens": cfg.get("max_output_tokens"),
            "temperature": cfg.get("temperature"),
            "cache_ttl_seconds": cfg.get("cache_ttl_seconds"),
            "timeout_seconds": cfg.get("timeout_seconds"),
            "max_retries": cfg.get("max_retries"),
        })
    return {
        "allowed_models": sorted(engine.allowed_models(db)),
        "pricing_per_million_usd": pricing.pricing_table(),
        "pricing_defaults": pricing.DEFAULT_PRICING,
        "limits": settings.get("ai.limits"),
        "routing": routing,
    }


# ---------------------------------------------------------------------------
# System settings
# ---------------------------------------------------------------------------
_SETTING_KEYS = set(engine.DEFAULT_SETTINGS)


def _validate_setting(key: str, value: dict[str, Any]) -> dict[str, Any]:
    if key == "ai.allowed_models":
        models = value.get("models")
        if not isinstance(models, list) or not models or len(models) > 30:
            raise ValueError("models must be a non-empty list (max 30).")
        cleaned = sorted({str(m).strip() for m in models if str(m).strip()})
        if any(len(m) > 80 for m in cleaned):
            raise ValueError("Model names must be at most 80 characters.")
        return {"models": cleaned}
    if key == "ai.pricing":
        cleaned = pricing._clean(value)
        if len(cleaned) != len(value):
            raise ValueError("Each model needs numeric, non-negative input and output prices.")
        return cleaned
    if key == "ai.limits":
        ceiling = int(value.get("max_output_tokens_ceiling", 8000))
        if not 256 <= ceiling <= 16000:
            raise ValueError("max_output_tokens_ceiling must be between 256 and 16000.")
        return {"max_output_tokens_ceiling": ceiling, "cache_enabled": bool(value.get("cache_enabled", True))}
    if key == "ai.disabled_workflows":
        keys = value.get("keys") or []
        unknown = [k for k in keys if k not in WORKFLOWS]
        if unknown:
            raise ValueError(f"Unknown workflow(s): {', '.join(map(str, unknown))}.")
        return {"keys": sorted(set(keys))}
    if key == "features":
        return {str(k)[:40]: bool(v) for k, v in value.items() if str(k) in engine.DEFAULT_SETTINGS["features"]}
    if key == "generation":
        suggestions = int(value.get("max_suggestions", 14))
        questions = int(value.get("max_questions", 15))
        if not 4 <= suggestions <= 30 or not 3 <= questions <= 11:
            raise ValueError("max_suggestions must be 4-30 and max_questions 3-15.")
        return {"max_suggestions": suggestions, "max_questions": questions}
    raise ValueError("Unknown setting.")


@router.get("/settings")
def get_system_settings(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    engine.invalidate_settings()
    return {"settings": engine.get_settings(db), "defaults": engine.DEFAULT_SETTINGS}


class SettingUpdate(BaseModel):
    value: dict[str, Any]


@router.put("/settings/{key}")
def update_system_setting(
    key: str, payload: SettingUpdate,
    admin: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    if key not in _SETTING_KEYS:
        raise HTTPException(status_code=404, detail="Unknown setting.")
    try:
        cleaned = _validate_setting(key, payload.value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    row = db.get(SystemSetting, key)
    previous = row.value if row else None
    if row is None:
        db.add(SystemSetting(key=key, value=cleaned, updated_by=admin.uid))
    else:
        row.value = cleaned
        row.updated_by = admin.uid
    _audit(db, admin, "setting.update", key, {"previous": previous, "new": cleaned})
    db.commit()
    engine.invalidate_settings()
    prompts.invalidate_cache()
    return {"key": key, "value": cleaned}


# ---------------------------------------------------------------------------
# Overview, users, errors, audit
# ---------------------------------------------------------------------------
@router.get("/overview")
def admin_overview(_: AuthUser = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    engine.get_settings(db)
    now = datetime.now(timezone.utc)
    d30, d1 = now - timedelta(days=30), now - timedelta(days=1)
    usage = AIUsageLog
    ai = db.execute(
        select(func.sum(usage.estimated_cost_usd),
               func.sum(case((usage.cache_hit.is_(False), 1), else_=0)),
               func.count(distinct(usage.firebase_uid)))
        .where(usage.created_at >= d30)
    ).one()
    billable = db.scalar(
        select(func.count(distinct(usage.workflow_id))).where(
            usage.created_at >= d30, usage.task_type == "resume_analysis",
            usage.success.is_(True), usage.cache_hit.is_(False),
        )
    ) or 0
    jobs_by_status = dict(db.execute(select(Job.status, func.count()).group_by(Job.status)).all())
    runs = db.execute(
        select(func.count(), func.sum(case((JobIngestionRun.status == "failed", 1), else_=0)),
               func.sum(JobIngestionRun.records_created))
        .where(JobIngestionRun.started_at >= d1)
    ).one()
    return {
        "users": {
            "total": db.scalar(select(func.count()).select_from(User)) or 0,
            "new_30d": db.scalar(select(func.count()).select_from(User).where(User.created_at >= d30)) or 0,
            # Distinct signed-in users who ran at least one AI task.
            "active_30d": int(ai[2] or 0),
        },
        "resumes": {
            "generated_total": db.scalar(select(func.count()).select_from(ResumeVersion)) or 0,
            "generated_30d": db.scalar(
                select(func.count()).select_from(ResumeVersion).where(ResumeVersion.created_at >= d30)
            ) or 0,
        },
        "ai": {
            "estimated_cost_usd_30d": _money(ai[0] or 0),
            "model_calls_30d": int(ai[1] or 0),
            "cost_is_estimate": True,
        },
        # One analysis consumes one credit or one subscription use.
        "billing": {"billable_analyses_30d": int(billable)},
        "jobs": {
            "total": sum(jobs_by_status.values()),
            "active": jobs_by_status.get("active", 0),
            "by_status": jobs_by_status,
            "sources": db.scalar(select(func.count()).select_from(JobSource)) or 0,
        },
        "ingestion_24h": {
            "runs": int(runs[0] or 0), "failed": int(runs[1] or 0), "jobs_created": int(runs[2] or 0),
        },
        "generated_at": now,
    }


@router.get("/users")
def admin_users(
    q: Optional[str] = Query(default=None, max_length=200),
    limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    """Read-only user directory (application users known to PostgreSQL)."""
    stmt = select(User)
    if q:
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(User.email.ilike(pattern) | User.display_name.ilike(pattern))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    users = list(db.scalars(stmt.order_by(User.created_at.desc()).limit(limit).offset(offset)))
    resume_counts = dict(db.execute(
        select(ResumeVersion.user_id, func.count()).where(ResumeVersion.user_id.in_([u.id for u in users]))
        .group_by(ResumeVersion.user_id)
    ).all()) if users else {}
    return {"total": total, "limit": limit, "offset": offset, "items": [{
        "id": u.id, "email": u.email, "display_name": u.display_name, "created_at": u.created_at,
        "resumes_generated": resume_counts.get(u.id, 0),
    } for u in users]}


@router.get("/errors")
def admin_errors(
    limit: int = Query(default=40, ge=1, le=100),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    """Recent failed AI tasks and failed/partial ingestion runs."""
    ai_rows = db.scalars(
        select(AIUsageLog).where(AIUsageLog.success.is_(False))
        .order_by(AIUsageLog.created_at.desc()).limit(limit)
    )
    run_rows = db.execute(
        select(JobIngestionRun, JobSource.name).join(JobSource, JobSource.id == JobIngestionRun.source_id)
        .where(JobIngestionRun.status.in_(("failed", "partial")))
        .order_by(JobIngestionRun.started_at.desc()).limit(limit)
    )
    entries = [{
        "kind": "ai", "at": u.created_at, "title": u.task_type,
        "detail": f"{u.error_class or 'error'} on {u.model}",
    } for u in ai_rows] + [{
        "kind": "ingestion", "at": run.started_at, "title": name,
        "detail": f"{run.failure_class or run.status}: {(run.error_summary or '')[:300]}",
    } for run, name in run_rows]

    def _key(entry: dict) -> datetime:
        at = entry["at"]
        return at if at.tzinfo else at.replace(tzinfo=timezone.utc)

    entries.sort(key=_key, reverse=True)
    return {"entries": entries[:limit]}


@router.get("/audit")
def admin_audit(
    limit: int = Query(default=50, ge=1, le=200),
    _: AuthUser = Depends(require_admin), db: Session = Depends(get_db),
) -> dict:
    rows = db.scalars(select(AdminAuditLog).order_by(AdminAuditLog.created_at.desc()).limit(limit))
    return {"entries": [{
        "id": r.id, "admin_uid": r.admin_uid, "admin_email": r.admin_email, "action": r.action,
        "target": r.target, "detail": r.detail, "created_at": r.created_at,
    } for r in rows]}
