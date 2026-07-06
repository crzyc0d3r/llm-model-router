"""Load and validate the routing config.yaml into typed in-memory objects."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml


@dataclass
class ModelProvider:
    name: str
    provider: str
    model: str
    base_url: str
    api_key_env: str
    cost_per_1k_input_tokens: float
    cost_per_1k_output_tokens: float

    @property
    def api_key(self) -> Optional[str]:
        return os.environ.get(self.api_key_env)


@dataclass
class RoutingPreference:
    name: str
    model: str
    description: str
    keywords: List[str] = field(default_factory=list)


@dataclass
class AffinityConfig:
    ttl_seconds: int = 600
    header: str = "X-Session-Id"
    use_redis: bool = False


@dataclass
class RouterConfig:
    model_providers: Dict[str, ModelProvider]
    aliases: Dict[str, str]
    routing_preferences: List[RoutingPreference]
    cost_aware_candidates: List[str]
    affinity: AffinityConfig
    listener_host: str
    listener_port: int

    def provider(self, name: str) -> ModelProvider:
        try:
            return self.model_providers[name]
        except KeyError as exc:
            raise KeyError(f"Unknown model '{name}' in config.yaml") from exc

    def resolve_alias(self, alias: str) -> Optional[str]:
        return self.aliases.get(alias)


def load_config(path: str) -> RouterConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    providers = {
        p["name"]: ModelProvider(
            name=p["name"],
            provider=p["provider"],
            model=p["model"],
            base_url=p["base_url"],
            api_key_env=p["api_key_env"],
            cost_per_1k_input_tokens=float(p["cost_per_1k_input_tokens"]),
            cost_per_1k_output_tokens=float(p["cost_per_1k_output_tokens"]),
        )
        for p in raw.get("model_providers", [])
    }

    preferences = [
        RoutingPreference(
            name=pref["name"],
            model=pref["model"],
            description=pref["description"].strip(),
            keywords=[k.lower() for k in pref.get("keywords", [])],
        )
        for pref in raw.get("routing_preferences", [])
    ]

    affinity_raw = raw.get("affinity", {})
    affinity = AffinityConfig(
        ttl_seconds=int(affinity_raw.get("ttl_seconds", 600)),
        header=affinity_raw.get("header", "X-Session-Id"),
        use_redis=bool(affinity_raw.get("use_redis", False)),
    )

    listener = raw.get("listener", {})

    return RouterConfig(
        model_providers=providers,
        aliases=raw.get("aliases", {}) or {},
        routing_preferences=preferences,
        cost_aware_candidates=raw.get("cost_aware_group", {}).get("candidates", []),
        affinity=affinity,
        listener_host=listener.get("host", "0.0.0.0"),
        listener_port=int(listener.get("port", 12001)),
    )
