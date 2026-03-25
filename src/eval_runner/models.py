from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import Any


@dataclass(slots=True)
class CandidateResponse:
    name: str
    text: str
    latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvalCase:
    prompt: str
    responses: list[CandidateResponse]
    source: str = ""


@dataclass(slots=True)
class ConsensusResult:
    selected_response: CandidateResponse
    strategy: str
    confidence: float
    all_responses: list[CandidateResponse]
    reasoning: str


def load_case(path: str | Path) -> EvalCase:
    file_path = Path(path)
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    prompt = str(payload.get("prompt", "")).strip()
    raw_responses = payload.get("responses", [])
    responses: list[CandidateResponse] = []

    for index, item in enumerate(raw_responses, start=1):
        responses.append(
            CandidateResponse(
                name=str(item.get("name") or item.get("worker") or f"candidate-{index}"),
                text=str(item.get("text", "")),
                latency_ms=float(item.get("latency_ms", 0.0) or 0.0),
                tokens_per_second=float(item.get("tokens_per_second", 0.0) or 0.0),
                metadata=dict(item.get("metadata", {})),
            )
        )

    if not responses:
        raise ValueError(f"{file_path} does not contain any responses")

    return EvalCase(prompt=prompt, responses=responses, source=str(file_path))
