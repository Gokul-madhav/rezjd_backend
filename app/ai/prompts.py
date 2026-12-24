"""Prompt registry: resolution, safe rendering, validation and lifecycle.

Lifecycle of a prompt version::

    draft --(edit in place)--> draft
    draft --test--> testing --activate--> active
    active --(another version activated)--> archived
    archived --rollback/activate--> active

A version is editable only while it is a ``draft``. Anything that has been
tested or activated is immutable: "editing" it creates a new draft with the
next version number, so the exact prompt behind every past generation is
preserved. Exactly one version per workflow is active (``ai_prompt_assignments``).

Resolution at execution time: the active database version when the registry
tables are reachable; otherwise the built-in versioned prompt for that same
workflow (``workflows.BUILTIN_LABEL``). A workflow never resolves to another
workflow's prompt.
"""
from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai.workflows import BUILTIN_LABEL, WORKFLOWS, WorkflowSpec, get_workflow, list_workflows
from app.db.ai_models import (
    AIPromptAssignment,
    AIPromptAuditLog,
    AIPromptTemplate,
    AIPromptVersion,
)

logger = logging.getLogger(__name__)

_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")
_SECRET_HINT = re.compile(r"(sk-[A-Za-z0-9_-]{20,}|rzp_(live|test)_[A-Za-z0-9]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY)")
_CACHE_TTL_SECONDS = 60.0
_MAX_PROMPT_CHARS = 60_000

_MODEL_CONFIG_LIMITS = {
    "temperature": (0.0, 2.0),
    "max_output_tokens": (16, 16_000),
    "timeout_seconds": (5, 300),
    "max_retries": (0, 5),
    "cache_ttl_seconds": (0, 30 * 86_400),
}


class PromptValidationError(ValueError):
    """Raised with a list of human-readable problems (safe to show admins)."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


class PromptNotFound(LookupError):
    pass


@dataclass(frozen=True)
class ResolvedPrompt:
    workflow_key: str
    label: str                      # "v3" or "builtin-1"
    system_prompt: str
    user_prompt_template: str
    model_config: dict[str, Any]
    version_id: Optional[uuid.UUID] = None
    output_schema: Optional[dict[str, Any]] = None
    source: str = "builtin"         # "database" | "builtin"
    variables: dict[str, int] = field(default_factory=dict)

    @property
    def model(self) -> str:
        return str(self.model_config.get("model") or "")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def placeholders(*texts: str) -> set[str]:
    found: set[str] = set()
    for text in texts:
        found.update(_PLACEHOLDER.findall(text or ""))
    return found


def render_template(template: str, variables: dict[str, Any]) -> str:
    """Substitute ``{{name}}`` placeholders in a single pass.

    Values are inserted literally and never re-scanned, so user content that
    happens to contain ``{{...}}`` cannot pull in another variable.
    """

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise PromptValidationError([f"Missing value for variable {{{{{name}}}}}."])
        value = variables[name]
        return "" if value is None else str(value)

    return _PLACEHOLDER.sub(replace, template)


def prepare_variables(spec: WorkflowSpec, variables: dict[str, Any]) -> dict[str, str]:
    """Drop unknown variables and apply the per-variable context cap."""
    prepared: dict[str, str] = {}
    for name, cap in spec.variables.items():
        value = variables.get(name)
        text = "" if value is None else str(value)
        if cap and len(text) > cap:
            text = text[:cap]
        prepared[name] = text
    missing = [name for name in spec.required if not prepared.get(name, "").strip()]
    if missing:
        raise PromptValidationError([f"Required variable(s) empty: {', '.join(missing)}."])
    return prepared


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def clean_model_config(raw: Any, spec: WorkflowSpec) -> dict[str, Any]:
    """Merge an admin-supplied config over the workflow defaults, bounded."""
    base = dict(spec.model_config)
    base["options"] = dict(base.get("options") or {})
    if not isinstance(raw, dict):
        return base
    problems: list[str] = []
    for key in ("model", "fallback_model"):
        if key in raw:
            value = raw[key]
            if value in (None, ""):
                if key == "model":
                    problems.append("model is required.")
                else:
                    base[key] = None
            elif not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{2,80}", value.strip()):
                problems.append(f"{key} is not a valid model identifier.")
            else:
                base[key] = value.strip()
    for key, (low, high) in _MODEL_CONFIG_LIMITS.items():
        if key in raw and raw[key] is not None:
            try:
                number = float(raw[key])
            except (TypeError, ValueError):
                problems.append(f"{key} must be a number.")
                continue
            if not low <= number <= high:
                problems.append(f"{key} must be between {low} and {high}.")
                continue
            base[key] = number if key == "temperature" else int(number)
    if "json_mode" in raw:
        base["json_mode"] = bool(raw["json_mode"])
    if isinstance(raw.get("options"), dict):
        for key, value in raw["options"].items():
            if isinstance(key, str) and len(key) <= 40 and isinstance(value, (int, float, bool, str)):
                base["options"][key] = value
    if problems:
        raise PromptValidationError(problems)
    return base


def validate_prompt_fields(
    workflow_key: str,
    system_prompt: str,
    user_prompt_template: str,
    model_config: Any = None,
    output_schema: Any = None,
    *,
    allowed_models: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Validate a prompt for a workflow. Returns the cleaned model config."""
    problems: list[str] = []
    spec = WORKFLOWS.get(workflow_key)
    if spec is None:
        raise PromptValidationError([f"Unknown workflow '{workflow_key}'."])

    system_prompt = system_prompt or ""
    user_prompt_template = user_prompt_template or ""
    if not system_prompt.strip():
        problems.append("System prompt is empty.")
    if not user_prompt_template.strip():
        problems.append("User prompt template is empty.")
    if len(system_prompt) + len(user_prompt_template) > _MAX_PROMPT_CHARS:
        problems.append(f"Prompt is too long (max {_MAX_PROMPT_CHARS} characters).")
    if _SECRET_HINT.search(system_prompt) or _SECRET_HINT.search(user_prompt_template):
        problems.append("Prompt appears to contain a credential. Remove it.")

    used = placeholders(system_prompt, user_prompt_template)
    unsupported = sorted(used - set(spec.variables))
    if unsupported:
        problems.append(
            "Unsupported variable(s): " + ", ".join(f"{{{{{name}}}}}" for name in unsupported)
            + f". Allowed for this workflow: {', '.join(sorted(spec.variables))}."
        )
    missing = sorted(set(spec.required) - used)
    if missing:
        problems.append(
            "Required variable(s) not used: " + ", ".join(f"{{{{{name}}}}}" for name in missing) + "."
        )
    if re.search(r"\{\{[^}]*$|\{\{\s*\}\}", user_prompt_template, re.MULTILINE):
        problems.append("Template has a malformed {{placeholder}}.")

    cleaned: dict[str, Any] = {}
    try:
        cleaned = clean_model_config(model_config, spec)
    except PromptValidationError as exc:
        problems.extend(exc.problems)
    else:
        if allowed_models is not None:
            for key in ("model", "fallback_model"):
                model = cleaned.get(key)
                if model and model not in allowed_models:
                    problems.append(f"{key} '{model}' is not in the allowed model list.")
        if cleaned.get("json_mode") and "json" not in (system_prompt + user_prompt_template).lower():
            problems.append('JSON mode requires the word "JSON" to appear in the prompt.')

    schema = output_schema if output_schema is not None else spec.output_schema
    if schema is not None:
        if not isinstance(schema, dict) or schema.get("type") not in ("json", "text"):
            problems.append('Output schema must be {"type": "json"|"text", ...}.')
        elif schema["type"] == "json" and not isinstance(schema.get("required", []), list):
            problems.append('Output schema "required" must be a list of keys.')
        elif cleaned and schema["type"] == "json" and not cleaned.get("json_mode"):
            problems.append("This workflow expects JSON output; enable JSON mode.")
        elif cleaned and schema["type"] == "text" and cleaned.get("json_mode"):
            problems.append("This workflow expects raw text output; disable JSON mode.")

    if problems:
        raise PromptValidationError(problems)
    return cleaned


def validate_output(schema: Optional[dict[str, Any]], text: str, data: Any) -> list[str]:
    """Deterministic output check. Returns problems (empty when valid)."""
    if not schema:
        return [] if (text or "").strip() else ["Empty output."]
    if schema.get("type") == "json":
        if not isinstance(data, dict):
            return ["Output is not a JSON object."]
        missing = [key for key in schema.get("required", []) if key not in data]
        return [f"Missing key(s): {', '.join(missing)}."] if missing else []
    problems = []
    if not (text or "").strip():
        problems.append("Empty output.")
    for needle in schema.get("must_contain", []):
        if needle not in (text or ""):
            problems.append(f"Output does not contain {needle}.")
    return problems


# ---------------------------------------------------------------------------
# Resolution (with cache)
# ---------------------------------------------------------------------------
_cache_lock = threading.Lock()
_cache: dict[str, tuple[float, ResolvedPrompt]] = {}


def invalidate_cache(workflow_key: Optional[str] = None) -> None:
    with _cache_lock:
        if workflow_key is None:
            _cache.clear()
        else:
            _cache.pop(workflow_key, None)


def builtin_prompt(workflow_key: str) -> ResolvedPrompt:
    spec = get_workflow(workflow_key)
    return ResolvedPrompt(
        workflow_key=spec.key,
        label=BUILTIN_LABEL,
        system_prompt=spec.system_prompt,
        user_prompt_template=spec.user_prompt_template,
        model_config=clean_model_config(None, spec),
        output_schema=spec.output_schema,
        source="builtin",
        variables=dict(spec.variables),
    )


def _from_version(spec: WorkflowSpec, version: AIPromptVersion) -> ResolvedPrompt:
    try:
        model_config = clean_model_config(version.model_config_json, spec)
    except PromptValidationError:
        model_config = clean_model_config(None, spec)
    return ResolvedPrompt(
        workflow_key=spec.key,
        label=f"v{version.version_number}",
        system_prompt=version.system_prompt,
        user_prompt_template=version.user_prompt_template,
        model_config=model_config,
        version_id=version.id,
        output_schema=version.output_schema or spec.output_schema,
        source="database",
        variables=dict(spec.variables),
    )


def _open_session() -> Optional[Session]:
    from app.db.session import DatabaseUnavailable, get_session_factory

    try:
        return get_session_factory()()
    except DatabaseUnavailable:
        return None


_SEED_NOTE = "Seeded from "


def _is_outdated_seed(session: Session, version: AIPromptVersion) -> bool:
    """True for an untouched copy of an older built-in prompt.

    The registry stores the built-in prompts as version 1, so a release that
    improves them would otherwise never reach production. Versions written by
    an administrator are never outdated, and neither is an old seed that an
    administrator went back to after the new one was added.
    """
    note = version.change_note or ""
    if not note.startswith(_SEED_NOTE) or note == f"{_SEED_NOTE}{BUILTIN_LABEL}.":
        return False
    return session.scalar(
        select(AIPromptVersion.id).where(
            AIPromptVersion.template_id == version.template_id,
            AIPromptVersion.change_note == f"{_SEED_NOTE}{BUILTIN_LABEL}.",
        ).limit(1)
    ) is None


def get_active_prompt(workflow_key: str, db: Optional[Session] = None) -> ResolvedPrompt:
    """Resolve the prompt a workflow must use right now."""
    spec = get_workflow(workflow_key)
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(workflow_key)
        if hit and now - hit[0] < _CACHE_TTL_SECONDS:
            return hit[1]

    resolved: Optional[ResolvedPrompt] = None
    session = db or _open_session()
    owns = db is None and session is not None
    if session is not None:
        try:
            version = session.scalar(
                select(AIPromptVersion)
                .join(AIPromptAssignment, AIPromptAssignment.active_version_id == AIPromptVersion.id)
                .where(AIPromptAssignment.workflow_key == workflow_key)
            )
            if version is not None and not _is_outdated_seed(session, version):
                resolved = _from_version(spec, version)
        except Exception as exc:
            # Registry unreachable (outage, or migration 0010 not applied yet):
            # fall back to THIS workflow's built-in prompt and say so.
            logger.warning(
                "Prompt registry unavailable for %s (%s); using %s",
                workflow_key, type(exc).__name__, BUILTIN_LABEL,
            )
            try:
                session.rollback()
            except Exception:
                pass
        finally:
            if owns:
                session.close()

    if resolved is None:
        resolved = builtin_prompt(workflow_key)
    with _cache_lock:
        _cache[workflow_key] = (now, resolved)
    return resolved


def render_prompt(prompt: ResolvedPrompt, variables: dict[str, Any]) -> tuple[str, str]:
    spec = get_workflow(prompt.workflow_key)
    prepared = prepare_variables(spec, variables)
    return (
        render_template(prompt.system_prompt, prepared),
        render_template(prompt.user_prompt_template, prepared),
    )


# ---------------------------------------------------------------------------
# Registry management (admin)
# ---------------------------------------------------------------------------
def _audit(db: Session, admin_uid: str, admin_email: Optional[str], action: str, *,
           workflow_key: Optional[str] = None, version_id: Optional[uuid.UUID] = None,
           previous: Optional[uuid.UUID] = None, new: Optional[uuid.UUID] = None,
           detail: Optional[dict[str, Any]] = None) -> None:
    db.add(AIPromptAuditLog(
        admin_uid=admin_uid, admin_email=admin_email, action=action, workflow_key=workflow_key,
        prompt_version_id=version_id, previous_version_id=previous, new_version_id=new,
        detail=detail or {},
    ))


def sync_registry(db: Session, actor: str = "system") -> dict[str, int]:
    """Make sure every code-defined workflow has a template, a v1 and an assignment.

    Idempotent. Admin-authored versions are never modified or replaced. An
    active version that is an untouched copy of an older built-in prompt is
    archived and succeeded by a copy of the current one.
    """
    created = {"templates": 0, "versions": 0, "assignments": 0}

    def seed(template: AIPromptTemplate, spec: WorkflowSpec, number: int) -> AIPromptVersion:
        version = AIPromptVersion(
            template_id=template.id, version_number=number,
            system_prompt=spec.system_prompt, user_prompt_template=spec.user_prompt_template,
            model_config_json=clean_model_config(None, spec),
            variables_schema=[
                {"name": name, "required": name in spec.required, "max_chars": cap}
                for name, cap in spec.variables.items()
            ],
            output_schema=spec.output_schema, status="active",
            change_note=f"{_SEED_NOTE}{BUILTIN_LABEL}.", created_by=actor, updated_by=actor,
        )
        db.add(version)
        db.flush()
        created["versions"] += 1
        return version

    for spec in list_workflows():
        template = db.scalar(select(AIPromptTemplate).where(AIPromptTemplate.workflow_key == spec.key))
        if template is None:
            template = AIPromptTemplate(workflow_key=spec.key, name=spec.name, description=spec.description)
            db.add(template)
            db.flush()
            created["templates"] += 1
        latest = db.scalar(
            select(func.max(AIPromptVersion.version_number)).where(AIPromptVersion.template_id == template.id)
        )
        if not latest:
            seed(template, spec, 1)
        assignment = db.scalar(
            select(AIPromptAssignment).where(AIPromptAssignment.workflow_key == spec.key)
        )
        if assignment is None:
            active = db.scalar(
                select(AIPromptVersion)
                .where(AIPromptVersion.template_id == template.id, AIPromptVersion.status == "active")
                .order_by(AIPromptVersion.version_number.desc())
            ) or db.scalar(
                select(AIPromptVersion).where(AIPromptVersion.template_id == template.id)
                .order_by(AIPromptVersion.version_number)
            )
            db.add(AIPromptAssignment(workflow_key=spec.key, active_version_id=active.id, updated_by=actor))
            created["assignments"] += 1
        else:
            current = db.get(AIPromptVersion, assignment.active_version_id)
            if current is not None and _is_outdated_seed(db, current):
                current.status = "archived"
                assignment.previous_version_id = current.id
                assignment.active_version_id = seed(template, spec, (latest or 0) + 1).id
                assignment.updated_by = actor
    db.commit()
    if any(created.values()):
        invalidate_cache()
    return created


def get_template(db: Session, workflow_key: str) -> AIPromptTemplate:
    template = db.scalar(select(AIPromptTemplate).where(AIPromptTemplate.workflow_key == workflow_key))
    if template is None:
        raise PromptNotFound("Workflow has no prompt template. Sync the registry first.")
    return template


def get_version(db: Session, version_id: uuid.UUID) -> AIPromptVersion:
    version = db.get(AIPromptVersion, version_id)
    if version is None:
        raise PromptNotFound("Prompt version not found.")
    return version


def create_draft(
    db: Session, workflow_key: str, *, system_prompt: str, user_prompt_template: str,
    model_config: Any, output_schema: Any, change_note: Optional[str],
    admin_uid: str, admin_email: Optional[str], allowed_models: Optional[set[str]] = None,
) -> AIPromptVersion:
    spec = get_workflow(workflow_key)
    cleaned = _lenient_config(model_config, spec)
    template = get_template(db, workflow_key)
    next_number = (db.scalar(
        select(func.max(AIPromptVersion.version_number)).where(AIPromptVersion.template_id == template.id)
    ) or 0) + 1
    version = AIPromptVersion(
        template_id=template.id, version_number=next_number,
        system_prompt=system_prompt or "", user_prompt_template=user_prompt_template or "",
        model_config_json=cleaned,
        variables_schema=[
            {"name": name, "required": name in spec.required, "max_chars": cap}
            for name, cap in spec.variables.items()
        ],
        output_schema=output_schema if isinstance(output_schema, dict) else spec.output_schema,
        status="draft", change_note=(change_note or "")[:500] or None,
        created_by=admin_uid, updated_by=admin_uid,
    )
    db.add(version)
    db.flush()
    _audit(db, admin_uid, admin_email, "create_draft", workflow_key=workflow_key,
           version_id=version.id, detail={"version_number": next_number})
    db.commit()
    db.refresh(version)
    return version


def _lenient_config(model_config: Any, spec: WorkflowSpec) -> dict[str, Any]:
    """Drafts may be saved while incomplete; bounds are still enforced."""
    try:
        return clean_model_config(model_config, spec)
    except PromptValidationError:
        return clean_model_config(None, spec)


def update_draft(
    db: Session, version: AIPromptVersion, *, data: dict[str, Any],
    admin_uid: str, admin_email: Optional[str],
) -> AIPromptVersion:
    if version.status != "draft":
        raise PromptValidationError(
            ["Only drafts can be edited. Create a new draft from this version instead."]
        )
    spec = get_workflow(version.template.workflow_key)
    if "system_prompt" in data:
        version.system_prompt = data["system_prompt"] or ""
    if "user_prompt_template" in data:
        version.user_prompt_template = data["user_prompt_template"] or ""
    if "model_config" in data:
        version.model_config_json = clean_model_config(data["model_config"], spec)
    if "output_schema" in data and isinstance(data["output_schema"], dict):
        version.output_schema = data["output_schema"]
    if "change_note" in data:
        version.change_note = (data["change_note"] or "")[:500] or None
    version.updated_by = admin_uid
    _audit(db, admin_uid, admin_email, "update_draft", workflow_key=spec.key, version_id=version.id)
    db.commit()
    db.refresh(version)
    return version


def validate_version(version: AIPromptVersion, allowed_models: Optional[set[str]] = None) -> dict[str, Any]:
    return validate_prompt_fields(
        version.template.workflow_key, version.system_prompt, version.user_prompt_template,
        version.model_config_json, version.output_schema, allowed_models=allowed_models,
    )


def mark_tested(db: Session, version: AIPromptVersion) -> None:
    if version.status == "draft":
        version.status = "testing"
        db.commit()


def activate_version(
    db: Session, version: AIPromptVersion, *, admin_uid: str, admin_email: Optional[str],
    allowed_models: Optional[set[str]] = None, action: str = "activate",
) -> AIPromptAssignment:
    """Explicitly make ``version`` the one its workflow resolves."""
    workflow_key = version.template.workflow_key
    validate_version(version, allowed_models)
    assignment = db.scalar(
        select(AIPromptAssignment).where(AIPromptAssignment.workflow_key == workflow_key).with_for_update()
    )
    previous_id = assignment.active_version_id if assignment else None
    if previous_id == version.id:
        return assignment
    if assignment is None:
        assignment = AIPromptAssignment(workflow_key=workflow_key, active_version_id=version.id)
        db.add(assignment)
    else:
        previous = db.get(AIPromptVersion, previous_id)
        if previous is not None and previous.status == "active":
            previous.status = "archived"
        assignment.previous_version_id = previous_id
        assignment.active_version_id = version.id
    assignment.updated_by = admin_uid
    version.status = "active"
    version.updated_by = admin_uid
    _audit(db, admin_uid, admin_email, action, workflow_key=workflow_key, version_id=version.id,
           previous=previous_id, new=version.id,
           detail={"version_number": version.version_number})
    db.commit()
    invalidate_cache(workflow_key)
    db.refresh(assignment)
    return assignment


def rollback_assignment(
    db: Session, workflow_key: str, *, admin_uid: str, admin_email: Optional[str],
    target_version_id: Optional[uuid.UUID] = None,
) -> AIPromptAssignment:
    """Restore the previously active version (or a specific earlier one)."""
    assignment = db.scalar(select(AIPromptAssignment).where(AIPromptAssignment.workflow_key == workflow_key))
    if assignment is None:
        raise PromptNotFound("Workflow has no active assignment.")
    target_id = target_version_id or assignment.previous_version_id
    if target_id is None:
        raise PromptValidationError(["There is no previous version to roll back to."])
    target = get_version(db, target_id)
    if target.template.workflow_key != workflow_key:
        raise PromptValidationError(["That version belongs to a different workflow."])
    if target.status == "draft":
        raise PromptValidationError(["A draft that was never active cannot be a rollback target."])
    return activate_version(db, target, admin_uid=admin_uid, admin_email=admin_email, action="rollback")


def archive_version(db: Session, version: AIPromptVersion, *, admin_uid: str,
                    admin_email: Optional[str]) -> AIPromptVersion:
    if version.status == "active":
        raise PromptValidationError(["The active version cannot be archived. Activate another one first."])
    version.status = "archived"
    version.updated_by = admin_uid
    _audit(db, admin_uid, admin_email, "archive", workflow_key=version.template.workflow_key,
           version_id=version.id)
    db.commit()
    db.refresh(version)
    return version
