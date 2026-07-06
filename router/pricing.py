"""Cost-aware model selection.

Given a list of candidate model names that are considered functionally
interchangeable for a task (config.yaml: cost_aware_group.candidates), order
them cheapest-first using each provider's per-1k-token rates, so the
cheapest qualifying model is tried first and the others act as fallbacks.
"""
from __future__ import annotations

from typing import List

from .config import ModelProvider, RouterConfig


def estimate_cost_usd(
    provider: ModelProvider, input_tokens: int, output_tokens: int
) -> float:
    return (
        input_tokens / 1000 * provider.cost_per_1k_input_tokens
        + output_tokens / 1000 * provider.cost_per_1k_output_tokens
    )


def cheapest_first(config: RouterConfig, candidate_names: List[str]) -> List[str]:
    """Return candidate model names sorted from cheapest to most expensive,
    using a representative estimate (1000 input / 250 output tokens)."""

    def cost_key(name: str) -> float:
        provider = config.provider(name)
        return estimate_cost_usd(provider, input_tokens=1000, output_tokens=250)

    return sorted(candidate_names, key=cost_key)
