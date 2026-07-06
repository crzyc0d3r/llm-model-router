"""Observability console: `python -m obs.cli` prints a per-request table
(model used, routing mode, tokens, estimated USD cost) from the router's
request log, plus totals per model. Equivalent to the `planoai obs` console
described in the writeup this project is based on.
"""
from __future__ import annotations

import os
from collections import defaultdict

from router.logging_store import RequestLog

LOG_PATH = os.environ.get("ROUTER_LOG_PATH", "logs/requests.jsonl")


def main() -> None:
    log = RequestLog(LOG_PATH)
    entries = log.read_all()

    if not entries:
        print(f"No requests logged yet at {LOG_PATH}.")
        return

    header = f"{'time':>10}  {'mode':<11} {'preference':<16} {'model':<18} {'tokens':>8}  {'cost($)':>9}  prompt"
    print(header)
    print("-" * len(header))

    totals = defaultdict(lambda: {"count": 0, "cost": 0.0})
    for e in entries:
        tokens = e.input_tokens + e.output_tokens
        print(
            f"{e.timestamp:>10.0f}  {e.route_mode:<11} {(e.matched_preference or '-'): <16} "
            f"{e.model_used:<18} {tokens:>8}  {e.cost_usd:>9.5f}  {e.prompt_preview[:40]}"
        )
        totals[e.model_used]["count"] += 1
        totals[e.model_used]["cost"] += e.cost_usd

    print()
    print("Totals by model:")
    grand_total = 0.0
    for model, stats in sorted(totals.items(), key=lambda kv: -kv[1]["cost"]):
        print(f"  {model:<18} requests={stats['count']:<5} cost=${stats['cost']:.5f}")
        grand_total += stats["cost"]
    print(f"  {'ALL':<18} requests={len(entries):<5} cost=${grand_total:.5f}")


if __name__ == "__main__":
    main()
