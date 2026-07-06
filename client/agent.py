"""A minimal chat-agent client, standing in for the "Hermes Agent" in the
walkthrough this project is based on. It never talks to a model provider
directly - every request goes to the router proxy's OpenAI-compatible
endpoint, which decides which model actually answers.

Usage:
    python -m client.agent                       # interactive REPL
    python -m client.agent "explain decorators"   # single prompt, one-shot
"""
from __future__ import annotations

import sys
import uuid

import httpx

ROUTER_URL = "http://127.0.0.1:12001/v1/chat/completions"


def ask(prompt: str, session_id: str) -> dict:
    # trust_env=False: talk to the local router directly, ignoring any
    # HTTP(S)_PROXY environment variables configured for outbound internet
    # traffic (they should not apply to a same-host proxy call).
    with httpx.Client(trust_env=False, timeout=30.0) as client:
        resp = client.post(
            ROUTER_URL,
            json={"messages": [{"role": "user", "content": prompt}]},
            headers={"X-Session-Id": session_id},
        )
    resp.raise_for_status()
    return resp.json()


def _print_result(data: dict) -> None:
    meta = data.get("router_meta", {})
    content = data["choices"][0]["message"]["content"]
    print(f"[routed to {data['model']} | mode={meta.get('route_mode')} "
          f"| preference={meta.get('matched_preference')} | ~${meta.get('cost_usd')}]")
    print(content)


def main() -> None:
    session_id = str(uuid.uuid4())

    if len(sys.argv) > 1:
        _print_result(ask(" ".join(sys.argv[1:]), session_id))
        return

    print("llm-model-router demo agent. Session:", session_id)
    print("Type a prompt (or 'quit').")
    while True:
        try:
            prompt = input("> ")
        except EOFError:
            break
        if prompt.strip().lower() in {"quit", "exit"}:
            break
        if not prompt.strip():
            continue
        _print_result(ask(prompt, session_id))


if __name__ == "__main__":
    main()
