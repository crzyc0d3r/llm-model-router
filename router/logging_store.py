"""Append-only JSONL request log, read by the `router-obs` console."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import List, Optional


@dataclass
class RequestLogEntry:
    timestamp: float
    session_id: Optional[str]
    route_mode: str  # "model" | "alias" | "preference" | "cost_aware" | "affinity"
    matched_preference: Optional[str]
    model_used: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    prompt_preview: str


class RequestLog:
    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def append(self, entry: RequestLogEntry) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry)) + "\n")

    def read_all(self) -> List[RequestLogEntry]:
        if not os.path.exists(self.path):
            return []
        entries = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entries.append(RequestLogEntry(**json.loads(line)))
        return entries


def now() -> float:
    return time.time()
