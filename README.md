# llm-model-router

A small, self-contained LLM routing proxy. It sits between a chat client and
several model providers, reads each incoming prompt, and decides which
model should actually answer it — without the calling application ever
naming a model.

## Why

Agents rarely make one LLM call per user turn. A single request usually
triggers several calls in sequence (plan, call a tool, read the result,
analyze it), each of a different character: some need a strong reasoning
model, most don't. Hardcoding one model for everything is either wasteful
(always the expensive model) or brittle (always the cheap one). Routing
per-call, based on what the prompt actually needs, is what makes it
possible to use the cheap model by default and only pay for the expensive
one when a task actually calls for it.

This project implements the four routing behaviors that matter for that:

- **Preference-aligned routing** — plain-English task descriptions in
  `config.yaml` (`routing_preferences`) are matched against each incoming
  prompt to pick a model, with no per-request code in the client.
- **Model / alias routing** — a client can still name an exact model, or a
  friendly alias (`fast-model`, `reasoning-model`) that maps to a real model
  in config, for cases where the caller *does* know what it wants.
- **Model affinity (session pinning)** — once a session has been routed to
  a model, every subsequent call carrying the same session id is pinned to
  that model for a TTL, so a multi-step task doesn't lose model context or
  invalidate a provider's prompt cache mid-task.
- **Cost-aware selection** — for a group of interchangeable models, the
  cheapest one is tried first, with the others as automatic fallback if it
  errors.

Every request is logged with the model chosen, tokens, and estimated cost,
and a small CLI (`obs/cli.py`) prints that log as a per-model cost report.

This is a from-scratch, minimal reimplementation built to understand and
demo those four behaviors concretely. It is not affiliated with, and much
smaller in scope than, the production projects it takes inspiration from:

- [katanemo/plano](https://github.com/katanemo/plano) — the AI-native proxy
  server this project's routing model (preference/alias/model routing,
  cost-aware selection, session affinity) is based on.
- [shepherd-agents/shepherd](https://github.com/shepherd-agents/shepherd) —
  a related agent-runtime versioning project, referenced for context but
  not reimplemented here.

## How it works

```mermaid
flowchart LR
    subgraph Client
        A[client/agent.py<br/>chat client]
    end

    subgraph Proxy["router/proxy.py — FastAPI proxy"]
        B{Session pinned?}
        C{Explicit model<br/>or alias?}
        D[classifier.py<br/>preference match]
        E{In cost-aware<br/>group?}
        F[pricing.py<br/>cheapest-first + fallback]
        G[providers.py<br/>call chosen model]
    end

    H[(affinity store<br/>in-memory or Redis)]
    I[(logs/requests.jsonl)]
    J[obs/cli.py<br/>cost report]

    A -- "POST /v1/chat/completions\nX-Session-Id header" --> B
    B -- "yes: reuse pinned model" --> G
    B -- no --> C
    C -- "yes" --> G
    C -- no --> D
    D --> E
    E -- "yes" --> F
    F --> G
    E -- no --> G
    G -- "record pin" --> H
    B -. read pin .-> H
    G -- "append entry" --> I
    I --> J
```

## Code map

| Path | Responsibility |
|---|---|
| `config.yaml` | Model providers (with per-1k-token pricing), aliases, routing preferences, the cost-aware candidate group, and affinity/listener settings. The single source of truth for routing behavior. |
| `router/config.py` | Loads and validates `config.yaml` into typed dataclasses (`RouterConfig`, `ModelProvider`, `RoutingPreference`, `AffinityConfig`). |
| `router/classifier.py` | Preference-aligned classification: scores a prompt against each `RoutingPreference`'s keywords and returns the best match. Narrow interface so a real LLM- or embedding-based classifier can replace the heuristic without touching the proxy. |
| `router/affinity.py` | Session-to-model pinning. `InMemoryAffinityStore` (default) and `RedisAffinityStore` (shared across replicas, opt-in via `affinity.use_redis`). |
| `router/pricing.py` | Cost-aware ordering: given a group of interchangeable models, sorts them cheapest-first using each provider's token rates. |
| `router/providers.py` | Talks to the chosen model. `MockChatProvider` (default, no API key / no network needed) and `OpenAICompatibleProvider` (real call to any OpenAI-compatible `/v1/chat/completions` endpoint — OpenAI, OpenRouter, a local vLLM/Ollama server, etc.), selected automatically based on whether an API key env var is set. |
| `router/logging_store.py` | Append-only JSONL request log read by the observability CLI. |
| `router/proxy.py` | The FastAPI app tying the above together: implements the routing precedence (affinity → explicit model/alias → cost-aware group → preference match) behind an OpenAI-compatible `/v1/chat/completions` endpoint. |
| `client/agent.py` | Minimal chat client (stand-in for an agent like "Hermes") that sends every prompt through the proxy instead of a model provider directly, and prints which model answered and why. |
| `obs/cli.py` | Reads `logs/requests.jsonl` and prints a per-request table plus per-model cost totals. |
| `tests/` | Unit tests for the classifier, cost ordering, and affinity TTL behavior. |

## Run it

```bash
pip install -r requirements.txt

# Start the router (defaults to the mock backend — no API keys needed)
uvicorn router.proxy:app --port 12001

# In another terminal: send prompts through it
python -m client.agent "what does the __init__ method do in Python?"
python -m client.agent "implement a rate limiter middleware for a FastAPI app using Redis"

# See the cost/routing report
python -m obs.cli
```

To use real models instead of the built-in mock backend, set the API key
env vars named in `config.yaml` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`)
before starting the router — never commit real keys to this repo. Any
OpenAI-compatible endpoint works; point a provider's `base_url` at
OpenRouter, a local Ollama/vLLM server, etc.

To share session pins across multiple router replicas, set
`affinity.use_redis: true` in `config.yaml` and export `REDIS_URL`.

Run the test suite with:

```bash
pytest
```
