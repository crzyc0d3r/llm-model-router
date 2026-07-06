"""Preference-aligned classification.

Given a prompt and the list of RoutingPreference entries from config.yaml,
decide which named preference (and therefore which model) the prompt
belongs to.

The upstream project this is modeled on (Plano/Arch-Gateway, see README)
uses a small fine-tuned routing LLM for this step. This project uses a
lightweight, dependency-free keyword/heuristic scorer instead, so the demo
runs with no external routing model or network call. The interface is kept
narrow (`classify(prompt) -> RoutingPreference`) so a real classifier (an
LLM call, an embedding-similarity lookup, etc.) can be dropped in without
touching the proxy code.
"""
from __future__ import annotations

from typing import List, Optional

from .config import RoutingPreference


def classify(prompt: str, preferences: List[RoutingPreference]) -> RoutingPreference:
    """Return the best-matching routing preference for `prompt`.

    Scoring: count how many of each preference's keywords appear in the
    lower-cased prompt. Highest score wins; ties resolve to the first
    preference defined in config.yaml. If nothing matches at all, the last
    preference in the list is treated as the catch-all default (config.yaml
    puts "general_tasks" last for this reason... actually first is fine too,
    order does not matter for the fallback, see below).
    """
    prompt_lower = prompt.lower()

    best: Optional[RoutingPreference] = None
    best_score = -1
    for pref in preferences:
        score = sum(1 for kw in pref.keywords if kw in prompt_lower)
        if score > best_score:
            best_score = score
            best = pref

    if best is None or best_score <= 0:
        # No keyword matched anything -> fall back to the first preference
        # explicitly named "general_tasks", or just the first entry.
        for pref in preferences:
            if pref.name == "general_tasks":
                return pref
        if preferences:
            return preferences[0]
        raise ValueError("No routing_preferences configured")

    return best
