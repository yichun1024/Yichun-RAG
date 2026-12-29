"""Evaluation dataset loading, runner and baseline comparison."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from rag_service.domain.models import ScoredChunk
from rag_service.evaluation.metrics import aggregate, case_metrics


class EvalCase(BaseModel):
    id: str
    question: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    relevant_documents: list[str] = Field(default_factory=list)
    filters: dict[str, Any] | None = None

    @property
    def total_relevant(self) -> int:
        return len(self.relevant_chunk_ids) or len(self.relevant_documents) or 1

    def is_relevant(self, chunk: ScoredChunk) -> bool:
        if self.relevant_chunk_ids:
            return chunk.id in self.relevant_chunk_ids
        if self.relevant_documents:
            return str(chunk.metadata.get("file_name", "")) in self.relevant_documents
        return False


def load_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cases.append(EvalCase.model_validate_json(line))
    return cases


class EvaluationRunner:
    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever

    async def run(
        self,
        cases: list[EvalCase],
        *,
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> dict[str, Any]:
        per_case: list[dict[str, Any]] = []
        metric_rows: list[dict[str, float]] = []
        latencies: list[float] = []
        for case in cases:
            started = time.perf_counter()
            hits: list[ScoredChunk] = await self.retriever.retrieve(
                case.question, top_k=top_k, threshold=threshold, filters=case.filters
            )
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)
            relevance = [case.is_relevant(hit) for hit in hits]
            metrics = case_metrics(relevance, case.total_relevant, top_k)
            metric_rows.append(metrics)
            per_case.append(
                {
                    "id": case.id,
                    "question": case.question,
                    "metrics": metrics,
                    "retrieved": [
                        {"id": hit.id, "score": hit.score, "file_name": hit.metadata.get("file_name", "")}
                        for hit in hits
                    ],
                    "latency_ms": round(latency_ms, 2),
                }
            )
        summary = aggregate(metric_rows)
        summary.update(
            {
                "cases": len(cases),
                "top_k": top_k,
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            }
        )
        return {"summary": summary, "per_case": per_case}


def compare_reports(baseline: dict[str, Any], current: dict[str, Any], *, tolerance: float = 0.0) -> dict[str, Any]:
    deltas: dict[str, float] = {}
    regressions: list[str] = []
    for key in ("hit_rate", "recall", "mrr"):
        base_value = float(baseline.get("summary", {}).get(key, 0.0))
        cur_value = float(current.get("summary", {}).get(key, 0.0))
        delta = round(cur_value - base_value, 4)
        deltas[key] = delta
        if delta < -tolerance:
            regressions.append(key)
    return {"deltas": deltas, "regressions": regressions, "passed": not regressions}
