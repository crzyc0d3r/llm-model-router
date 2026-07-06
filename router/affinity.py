"""Model affinity (session pinning).

Once a session id has been routed to a model, every subsequent request
carrying that same session id is pinned to that model for a configurable
TTL, regardless of how the new prompt classifies. This avoids two problems
described in the writeup this project is based on: losing prior-turn model
context, and invalidating provider-side prompt caches on every model switch.

Two backends are provided:
  - InMemoryAffinityStore: default, per-process, fine for a single replica
    or local demo.
  - RedisAffinityStore: shares pins across multiple proxy replicas. Only
    imports `redis` if actually constructed, so the package stays optional.
"""
from __future__ import annotations

import time
from typing import Optional, Protocol


class AffinityStore(Protocol):
    def get(self, session_id: str) -> Optional[str]:
        ...

    def set(self, session_id: str, model: str, ttl_seconds: int) -> None:
        ...


class InMemoryAffinityStore:
    def __init__(self) -> None:
        self._pins: dict[str, tuple[str, float]] = {}

    def get(self, session_id: str) -> Optional[str]:
        entry = self._pins.get(session_id)
        if entry is None:
            return None
        model, expires_at = entry
        if time.time() >= expires_at:
            del self._pins[session_id]
            return None
        return model

    def set(self, session_id: str, model: str, ttl_seconds: int) -> None:
        self._pins[session_id] = (model, time.time() + ttl_seconds)


class RedisAffinityStore:
    """Backs session pins with Redis so multiple proxy replicas share them."""

    def __init__(self, redis_url: str) -> None:
        import redis  # imported lazily; only required if use_redis: true

        self._client = redis.Redis.from_url(redis_url, decode_responses=True)

    def get(self, session_id: str) -> Optional[str]:
        return self._client.get(f"affinity:{session_id}")

    def set(self, session_id: str, model: str, ttl_seconds: int) -> None:
        self._client.set(f"affinity:{session_id}", model, ex=ttl_seconds)


def build_affinity_store(use_redis: bool, redis_url: Optional[str] = None) -> AffinityStore:
    if use_redis:
        if not redis_url:
            raise ValueError("affinity.use_redis is true but REDIS_URL is not set")
        return RedisAffinityStore(redis_url)
    return InMemoryAffinityStore()
