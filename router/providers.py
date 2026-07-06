"""Talks to the actual model backend for a chosen provider/model.

Two implementations:
  - MockChatProvider: default. No network calls, no API key required. Used
    so this project runs end-to-end out of the box. Returns a deterministic
    canned reply that names the model that answered, which is all the demo
    (and the tests) need to prove routing worked.
  - OpenAICompatibleProvider: real implementation for any OpenAI-compatible
    /v1/chat/completions endpoint (OpenAI, OpenRouter, a local vLLM/Ollama
    server, Anthropic-via-compatible-shim, etc). Used automatically when the
    provider's api_key_env is set in the environment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import httpx

from .config import ModelProvider


@dataclass
class ChatResult:
    content: str
    input_tokens: int
    output_tokens: int
    model_used: str


class ChatBackend:
    async def complete(self, provider: ModelProvider, messages: List[dict]) -> ChatResult:
        raise NotImplementedError


class MockChatProvider(ChatBackend):
    """Deterministic stand-in used when no API key is configured for a
    provider. Approximates token counts by word count / 0.75, which is
    close enough for the cost estimates this demo displays."""

    async def complete(self, provider: ModelProvider, messages: List[dict]) -> ChatResult:
        prompt = messages[-1]["content"] if messages else ""
        input_tokens = max(1, int(len(prompt.split()) / 0.75))
        reply = (
            f"[mock reply from {provider.name}] "
            f"I would answer: '{prompt[:120]}' here. "
            f"(Set {provider.api_key_env} to call the real model instead.)"
        )
        output_tokens = max(1, int(len(reply.split()) / 0.75))
        return ChatResult(
            content=reply,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_used=provider.name,
        )


class OpenAICompatibleProvider(ChatBackend):
    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self._timeout = timeout_seconds

    async def complete(self, provider: ModelProvider, messages: List[dict]) -> ChatResult:
        headers = {"Authorization": f"Bearer {provider.api_key}"}
        payload = {"model": provider.model, "messages": messages}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{provider.base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return ChatResult(
            content=choice,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            model_used=provider.name,
        )


def backend_for(provider: ModelProvider) -> ChatBackend:
    """Pick a real backend if credentials are present, otherwise mock."""
    if provider.api_key:
        return OpenAICompatibleProvider()
    return MockChatProvider()
