"""The routing proxy: an OpenAI-compatible /v1/chat/completions endpoint
that decides, per request, which configured model actually answers.

Precedence for choosing a model:
  1. Model affinity: if the request carries a known session id header and a
     pin is still active for it, reuse that model (skips classification
     entirely).
  2. Explicit "model": the client named an exact configured model.
  3. Explicit "alias": the client named a friendly alias from config.yaml.
  4. Cost-aware group: if the classified/explicit target is a member of
     `cost_aware_group.candidates`, try the cheapest candidate first and
     fall back to the next-cheapest on failure.
  5. Preference-aligned (default): classify the prompt against
     `routing_preferences` and route to the matched preference's model.

Every request is logged (model chosen, tokens, estimated cost) for the
`router-obs` console.
"""
from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from .affinity import AffinityStore, build_affinity_store
from .classifier import classify
from .config import RouterConfig, load_config
from .logging_store import RequestLog, RequestLogEntry, now
from .pricing import cheapest_first, estimate_cost_usd
from .providers import backend_for

CONFIG_PATH = os.environ.get("ROUTER_CONFIG", "config.yaml")
LOG_PATH = os.environ.get("ROUTER_LOG_PATH", "logs/requests.jsonl")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]


def create_app(config: Optional[RouterConfig] = None) -> FastAPI:
    cfg = config or load_config(CONFIG_PATH)
    redis_url = os.environ.get("REDIS_URL")
    affinity_store: AffinityStore = build_affinity_store(cfg.affinity.use_redis, redis_url)
    request_log = RequestLog(LOG_PATH)

    app = FastAPI(title="llm-model-router")
    app.state.config = cfg
    app.state.affinity_store = affinity_store
    app.state.request_log = request_log

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "models": list(cfg.model_providers.keys())}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest,
        x_session_id: Optional[str] = Header(default=None, alias=cfg.affinity.header),
    ) -> dict:
        messages = [m.model_dump() for m in req.messages]
        prompt = messages[-1]["content"] if messages else ""

        route_mode = "preference"
        matched_preference: Optional[str] = None
        target_model: Optional[str] = None

        # 1. Affinity pin takes priority over everything else.
        if x_session_id:
            pinned = affinity_store.get(x_session_id)
            if pinned:
                target_model = pinned
                route_mode = "affinity"

        # 2/3. Explicit model or alias from the client.
        if target_model is None and req.model:
            if req.model in cfg.model_providers:
                target_model = req.model
                route_mode = "model"
            else:
                alias_target = cfg.resolve_alias(req.model)
                if alias_target:
                    target_model = alias_target
                    route_mode = "alias"

        # 5. Preference-aligned classification (also used to decide which
        # cost-aware group applies, if any).
        if target_model is None:
            pref = classify(prompt, cfg.routing_preferences)
            matched_preference = pref.name
            target_model = pref.model
            route_mode = "preference"

        # 4. Cost-aware reordering: if the chosen model is part of a
        # configured interchangeable group, try cheapest-first with fallback.
        candidates = [target_model]
        if target_model in cfg.cost_aware_candidates:
            candidates = cheapest_first(cfg, cfg.cost_aware_candidates)
            route_mode = "cost_aware" if route_mode == "preference" else route_mode

        last_error: Optional[Exception] = None
        for candidate in candidates:
            provider = cfg.provider(candidate)
            backend = backend_for(provider)
            try:
                result = await backend.complete(provider, messages)
            except Exception as exc:  # noqa: BLE001 - deliberate fallback boundary
                last_error = exc
                continue

            cost = estimate_cost_usd(provider, result.input_tokens, result.output_tokens)

            if x_session_id:
                affinity_store.set(x_session_id, candidate, cfg.affinity.ttl_seconds)

            request_log.append(
                RequestLogEntry(
                    timestamp=now(),
                    session_id=x_session_id,
                    route_mode=route_mode,
                    matched_preference=matched_preference,
                    model_used=candidate,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    cost_usd=round(cost, 6),
                    prompt_preview=prompt[:160],
                )
            )

            return {
                "id": "chatcmpl-router",
                "object": "chat.completion",
                "model": candidate,
                "router_meta": {
                    "route_mode": route_mode,
                    "matched_preference": matched_preference,
                    "cost_usd": round(cost, 6),
                },
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": result.input_tokens,
                    "completion_tokens": result.output_tokens,
                    "total_tokens": result.input_tokens + result.output_tokens,
                },
            }

        raise HTTPException(status_code=502, detail=f"All candidates failed: {last_error}")

    return app


app = create_app()
