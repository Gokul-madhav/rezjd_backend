"""Model price table and cost estimation.

Costs produced here are ESTIMATES: tokens reported by the provider multiplied
by the configured list price. They are not provider invoices. Prices are USD
per one million tokens and can be overridden without a deploy:

* ``AI_MODEL_PRICING_JSON`` environment variable, or
* the ``ai.pricing`` system setting (admin > AI Cost Control).

A model with no configured price yields ``None`` (shown as "unpriced") rather
than a guessed number.
"""
from __future__ import annotations

import json
import logging
import os
from decimal import Decimal
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Published list prices at the time of writing. Verify against the provider's
# pricing page and correct them in AI Cost Control if they have changed.
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 2.50, "cached_input": 1.25, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "gpt-5.4": {"input": 2.50, "cached_input": 0.25, "output": 15.00},
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    "gpt-4.1": {"input": 2.00, "cached_input": 0.50, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "cached_input": 0.10, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "cached_input": 0.025, "output": 0.40},
}

_MILLION = Decimal(1_000_000)
_override: Optional[dict[str, dict[str, float]]] = None


def _clean(table: Any) -> dict[str, dict[str, float]]:
    cleaned: dict[str, dict[str, float]] = {}
    if not isinstance(table, dict):
        return cleaned
    for model, prices in table.items():
        if not isinstance(model, str) or not isinstance(prices, dict):
            continue
        try:
            entry = {
                "input": float(prices["input"]),
                "output": float(prices["output"]),
            }
            entry["cached_input"] = float(prices.get("cached_input", entry["input"]))
        except (KeyError, TypeError, ValueError):
            continue
        if min(entry.values()) < 0:
            continue
        cleaned[model.strip()[:80]] = entry
    return cleaned


def _env_pricing() -> dict[str, dict[str, float]]:
    raw = os.getenv("AI_MODEL_PRICING_JSON", "").strip()
    if not raw:
        return {}
    try:
        return _clean(json.loads(raw))
    except ValueError:
        logger.warning("AI_MODEL_PRICING_JSON is not valid JSON; ignoring it.")
        return {}


def set_pricing_override(table: Optional[dict[str, Any]]) -> None:
    """Install the admin-configured table (called when settings load/change)."""
    global _override
    _override = _clean(table) if table else None


def pricing_table() -> dict[str, dict[str, float]]:
    table = dict(DEFAULT_PRICING)
    table.update(_env_pricing())
    if _override:
        table.update(_override)
    return table


def _price_for(model: str) -> Optional[dict[str, float]]:
    table = pricing_table()
    if model in table:
        return table[model]
    # Dated snapshots ("gpt-4o-2024-08-06") bill at the base model's price.
    for known in sorted(table, key=len, reverse=True):
        if model.startswith(known + "-"):
            return table[known]
    return None


def estimate_cost(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> Optional[Decimal]:
    price = _price_for(model)
    if price is None:
        return None
    cached = max(0, min(cached_tokens, input_tokens))
    fresh = max(0, input_tokens - cached)
    cost = (
        Decimal(fresh) * Decimal(str(price["input"]))
        + Decimal(cached) * Decimal(str(price["cached_input"]))
        + Decimal(max(0, output_tokens)) * Decimal(str(price["output"]))
    ) / _MILLION
    return cost.quantize(Decimal("0.000001"))
