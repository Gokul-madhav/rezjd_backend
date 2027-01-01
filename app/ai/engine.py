"""Central AI execution: prompt resolution -> model routing -> usage tracking.

Every model call in the application goes through :func:`run_task`. It

1. resolves the active prompt for the workflow (``app.ai.prompts``),
2. applies per-variable context caps and renders the template,
3. returns a cached result when the same user already paid for the same
   input + prompt version + model,
4. calls the routed model with an output-token limit and timeout, retrying
   transient failures only, then one optional fallback model,
5. validates the output shape,
6. records one usage row (tokens, estimated cost, duration, cache hit).

No endpoint chooses a model or embeds a prompt on its own.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Callable, Optional

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.ai import pricing
from app.ai.prompts import (
    PromptValidationError,
    ResolvedPrompt,
    get_active_prompt,
    render_prompt,
    validate_output,
)
from app.db.ai_models import AICacheEntry, AIUsageLog, SystemSetting

logger = logging.getLogger(__name__)


class AITaskError(RuntimeError):
    """A model task failed after its allowed attempts (message is log-safe)."""

    def __init__(self, message: str, error_class: str = "AITaskError"):
        super().__init__(message)
        self.error_class = error_class


class AITaskDisabled(AITaskError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_tokens += other.cached_tokens


@dataclass
class AIResult:
    workflow_key: str
    text: str
    data: Any
    model: str
    usage: Usage
    estimated_cost_usd: Optional[Decimal]
    duration_ms: int
    cache_hit: bool
    prompt_label: str
    prompt_version_id: Optional[uuid.UUID]
    attempts: int = 1


@dataclass
class AIContext:
    """Who a task runs for. ``workflow_id`` groups one resume flow's tasks."""

    uid: Optional[str] = None
    workflow_id: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


# A transport takes (model, system, user, params) and returns (text, Usage, finish_reason).
Transport = Callable[[str, str, str, dict[str, Any]], tuple[str, Usage, str]]
_transport_override: Optional[Transport] = None


def set_transport_for_tests(transport: Optional[Transport]) -> None:
    global _transport_override
    _transport_override = transport


# ---------------------------------------------------------------------------
# Provider transport (OpenAI chat completions)
# ---------------------------------------------------------------------------
def _is_reasoning_model(model: str) -> bool:
    name = model.lower()
    return name.startswith(("o1", "o3", "o4", "gpt-5"))


def _openai_transport(model: str, system: str, user: str, params: dict[str, Any]) -> tuple[str, Usage, str]:
    from app.services import gpt_service  # lazy: gpt_service imports this module

    client = gpt_service._get_client().with_options(
        timeout=float(params.get("timeout_seconds") or 60),
        max_retries=int(params.get("max_retries") or 0),
    )
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_completion_tokens": int(params["max_output_tokens"]),
    }
    if not _is_reasoning_model(model):
        kwargs["temperature"] = float(params.get("temperature", 0.2))
    if params.get("json_mode"):
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    choice = response.choices[0]
    raw_usage = getattr(response, "usage", None)
    cached = 0
    details = getattr(raw_usage, "prompt_tokens_details", None)
    if details is not None:
        cached = int(getattr(details, "cached_tokens", 0) or 0)
    usage = Usage(
        input_tokens=int(getattr(raw_usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(raw_usage, "completion_tokens", 0) or 0),
        cached_tokens=cached,
    )
    return (choice.message.content or "").strip(), usage, str(choice.finish_reason or "")


def _is_transient(exc: Exception) -> bool:
    """Timeouts, connection drops, 429 and 5xx. Never 4xx request errors."""
    name = type(exc).__name__
    if name in {"APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError"}:
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


# ---------------------------------------------------------------------------
# Settings (admin-editable, cached briefly)
# ---------------------------------------------------------------------------
DEFAULT_SETTINGS: dict[str, Any] = {
    "ai.allowed_models": {"models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "gpt-4.1-nano", "gpt-5.4", "gpt-5.4-mini"]},
    "ai.pricing": {},
    # Per-task guard rails applied on top of the prompt's own model config.
    "ai.limits": {"max_output_tokens_ceiling": 8000, "cache_enabled": True},
    "ai.disabled_workflows": {"keys": []},
    "features": {"resume_roast": True, "job_alerts": True, "suggestion_regenerate": True},
    "generation": {"max_suggestions": 14, "max_questions": 15},
}
_settings_cache: tuple[float, dict[str, Any]] = (0.0, {})
_SETTINGS_TTL = 60.0


def _open_session() -> Optional[Session]:
    from app.db.session import DatabaseUnavailable, get_session_factory

    try:
        return get_session_factory()()
    except DatabaseUnavailable:
        return None


def invalidate_settings() -> None:
    global _settings_cache
    _settings_cache = (0.0, {})


def get_settings(db: Optional[Session] = None) -> dict[str, Any]:
    """Defaults merged with admin overrides from ``system_settings``."""
    global _settings_cache
    now = time.monotonic()
    if _settings_cache[1] and now - _settings_cache[0] < _SETTINGS_TTL:
        return _settings_cache[1]
    merged = {key: dict(value) for key, value in DEFAULT_SETTINGS.items()}
    session = db or _open_session()
    owns = db is None and session is not None
    if session is not None:
        try:
            for row in session.scalars(select(SystemSetting)):
                if row.key in merged and isinstance(row.value, dict):
                    merged[row.key] = {**merged[row.key], **row.value}
        except Exception as exc:
            logger.warning("System settings unavailable (%s); using defaults", type(exc).__name__)
            try:
                session.rollback()
            except Exception:
                pass
        finally:
            if owns:
                session.close()
    pricing.set_pricing_override(merged.get("ai.pricing") or None)
    _settings_cache = (now, merged)
    return merged


def allowed_models(db: Optional[Session] = None) -> set[str]:
    models = get_settings(db).get("ai.allowed_models", {}).get("models") or []
    return {m for m in models if isinstance(m, str)}


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def _cache_key(prompt: ResolvedPrompt, model: str, system: str, user: str, uid: str) -> str:
    digest = hashlib.sha256()
    for part in (uid, prompt.workflow_key, str(prompt.version_id or prompt.label), model, system, user):
        digest.update(part.encode("utf-8", "replace"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _cache_get(key: str, uid: str) -> Optional[str]:
    session = _open_session()
    if session is None:
        return None
    try:
        entry = session.scalar(
            select(AICacheEntry).where(AICacheEntry.cache_key == key, AICacheEntry.scope_uid == uid)
        )
        if entry is None:
            return None
        expires = entry.expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires <= datetime.now(timezone.utc):
            return None
        return entry.payload
    except Exception:
        logger.debug("AI cache read failed", exc_info=True)
        return None
    finally:
        session.close()


def _cache_put(key: str, uid: str, task_type: str, payload: str, ttl_seconds: int) -> None:
    session = _open_session()
    if session is None:
        return
    try:
        session.execute(delete(AICacheEntry).where(AICacheEntry.cache_key == key))
        session.add(AICacheEntry(
            cache_key=key, scope_uid=uid, task_type=task_type, payload=payload,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds),
        ))
        session.commit()
    except Exception:
        session.rollback()
        logger.debug("AI cache write failed", exc_info=True)
    finally:
        session.close()


def purge_expired_cache(db: Session) -> int:
    result = db.execute(delete(AICacheEntry).where(AICacheEntry.expires_at < datetime.now(timezone.utc)))
    db.commit()
    return result.rowcount or 0


# ---------------------------------------------------------------------------
# Usage log
# ---------------------------------------------------------------------------
def _record_usage(
    *, ctx: AIContext, prompt: ResolvedPrompt, model: str, usage: Usage, cost: Optional[Decimal],
    duration_ms: int, attempts: int, success: bool, cache_hit: bool, error_class: Optional[str],
) -> None:
    logger.info(
        "ai_task task=%s model=%s prompt=%s in=%d out=%d cached=%d cost=%s ms=%d attempts=%d "
        "ok=%s cache_hit=%s err=%s",
        prompt.workflow_key, model, prompt.label, usage.input_tokens, usage.output_tokens,
        usage.cached_tokens, cost if cost is not None else "unpriced", duration_ms, attempts,
        success, cache_hit, error_class,
    )
    session = _open_session()
    if session is None:
        return
    try:
        session.add(AIUsageLog(
            firebase_uid=ctx.uid, workflow_id=ctx.workflow_id, task_type=prompt.workflow_key,
            prompt_version_id=prompt.version_id, prompt_version_label=prompt.label, model=model,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens, estimated_cost_usd=cost, duration_ms=duration_ms,
            attempts=attempts, success=success, cache_hit=cache_hit, error_class=error_class,
        ))
        session.commit()
    except Exception:
        session.rollback()
        logger.debug("AI usage log write failed", exc_info=True)
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------
def strip_fences(text: str) -> str:
    text = (text or "").strip()
    if not text.startswith("```"):
        return text
    body = text.split("```", 2)[1] if text.count("```") >= 2 else text[3:]
    first, _, rest = body.partition("\n")
    if first.strip().lower() in {"json", "latex", "tex", ""}:
        body = rest
    return body.strip()


def _parse(prompt: ResolvedPrompt, text: str) -> Any:
    if not prompt.model_config.get("json_mode"):
        return None
    try:
        return json.loads(strip_fences(text))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_task(
    workflow_key: str,
    variables: dict[str, Any],
    *,
    ctx: Optional[AIContext] = None,
    prompt: Optional[ResolvedPrompt] = None,
    model_override: Optional[str] = None,
    use_cache: bool = True,
    record: bool = True,
) -> AIResult:
    """Run one logical AI task. Raises :class:`AITaskError` on failure."""
    ctx = ctx or AIContext()
    settings = get_settings()
    if workflow_key in (settings.get("ai.disabled_workflows", {}).get("keys") or []):
        raise AITaskDisabled(f"Workflow '{workflow_key}' is disabled by an administrator.", "disabled")

    prompt = prompt or get_active_prompt(workflow_key)
    cfg = dict(prompt.model_config)
    ceiling = int(settings.get("ai.limits", {}).get("max_output_tokens_ceiling") or 8000)
    cfg["max_output_tokens"] = max(16, min(int(cfg.get("max_output_tokens") or 1000), ceiling))
    try:
        system, user = render_prompt(prompt, variables)
    except PromptValidationError as exc:
        raise AITaskError(f"Prompt for '{workflow_key}' could not be rendered: {exc}", "prompt_render") from exc

    primary = model_override or cfg.get("model") or ""
    if not primary:
        raise AITaskError(f"No model configured for '{workflow_key}'.", "configuration")
    models = [primary]
    fallback = cfg.get("fallback_model")
    if fallback and fallback != primary and not model_override:
        models.append(fallback)

    ttl = int(cfg.get("cache_ttl_seconds") or 0)
    cache_on = bool(
        use_cache and ttl > 0 and ctx.uid and settings.get("ai.limits", {}).get("cache_enabled", True)
    )
    started = time.perf_counter()
    cache_key = _cache_key(prompt, primary, system, user, ctx.uid or "") if cache_on else ""

    if cache_on:
        cached = _cache_get(cache_key, ctx.uid or "")
        if cached is not None:
            data = _parse(prompt, cached)
            if not validate_output(prompt.output_schema, cached, data):
                duration = int((time.perf_counter() - started) * 1000)
                if record:
                    _record_usage(ctx=ctx, prompt=prompt, model=primary, usage=Usage(),
                                  cost=Decimal("0"), duration_ms=duration, attempts=0,
                                  success=True, cache_hit=True, error_class=None)
                return AIResult(workflow_key, cached, data, primary, Usage(), Decimal("0"), duration,
                                True, prompt.label, prompt.version_id, attempts=0)

    transport = _transport_override or _openai_transport
    total = Usage()
    total_cost: Optional[Decimal] = Decimal("0")
    attempts = 0
    last_error = "unknown error"
    last_class = "AITaskError"
    used_model = primary

    for model in models:
        used_model = model
        # One paid re-ask is allowed when the output is unusable (invalid
        # JSON / missing keys); transport-level retries are handled inside
        # the SDK and only for transient failures.
        for _ in range(2):
            attempts += 1
            try:
                text, usage, finish = transport(model, system, user, cfg)
            except AITaskError:
                raise
            except Exception as exc:
                from fastapi import HTTPException

                if isinstance(exc, HTTPException):
                    raise  # e.g. 503 when no API key is configured
                last_error = f"{type(exc).__name__}"
                last_class = type(exc).__name__
                logger.warning("AI task %s failed on %s (%s)", workflow_key, model, last_class)
                # Transient errors already exhausted the SDK's retries, and
                # request errors will not improve: move to the fallback model.
                break
            total.add(usage)
            cost = pricing.estimate_cost(model, usage.input_tokens, usage.output_tokens, usage.cached_tokens)
            total_cost = None if (cost is None or total_cost is None) else total_cost + cost
            if finish == "length":
                last_error, last_class = "Output hit the token limit.", "output_truncated"
                break  # asking again with the same limit would truncate again
            data = _parse(prompt, text)
            problems = validate_output(prompt.output_schema, text, data)
            if problems:
                last_error, last_class = "; ".join(problems), "invalid_output"
                continue
            duration = int((time.perf_counter() - started) * 1000)
            if cache_on:
                _cache_put(cache_key, ctx.uid or "", workflow_key, text, ttl)
            if record:
                _record_usage(ctx=ctx, prompt=prompt, model=model, usage=total, cost=total_cost,
                              duration_ms=duration, attempts=attempts, success=True,
                              cache_hit=False, error_class=None)
            return AIResult(workflow_key, text, data, model, total, total_cost, duration, False,
                            prompt.label, prompt.version_id, attempts=attempts)

    duration = int((time.perf_counter() - started) * 1000)
    if record:
        _record_usage(ctx=ctx, prompt=prompt, model=used_model, usage=total, cost=total_cost,
                      duration_ms=duration, attempts=attempts, success=False, cache_hit=False,
                      error_class=last_class[:80])
    raise AITaskError(f"AI task '{workflow_key}' failed: {last_error}", last_class)
