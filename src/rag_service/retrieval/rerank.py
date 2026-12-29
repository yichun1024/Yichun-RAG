"""Rerank stage: coarse recall -> cross-encoder rerank -> top-k, with graceful degradation."""

from __future__ import annotations

from typing import Any

from rag_service.core.logging import get_logger
from rag_service.core.resilience import CircuitBreaker
from rag_service.domain.models import ScoredChunk
from rag_service.domain.ports import Reranker

logger = get_logger("rag_service.rerank")


class RerankRetriever:
    def __init__(
        self,
        *,
        base_retriever: Any,
        reranker: Reranker | None,
        top_k: int = 5,
        candidate_k: int = 20,
        enabled: bool = True,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.enabled = enabled
        self.breaker = breaker or CircuitBreaker("rerank", failure_threshold=3, recovery_timeout=30.0)

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        final_k = top_k or self.top_k
        if not self.enabled or self.reranker is None:
            return await self.base_retriever.retrieve(query, top_k=final_k, threshold=threshold, filters=filters)
        candidates: list[ScoredChunk] = await self.base_retriever.retrieve(
            query,
            top_k=max(self.candidate_k, final_k),
            threshold=threshold,
            filters=filters,
        )
        if len(candidates) <= 1:
            return candidates[:final_k]
        if not self.breaker.allow_request():
            logger.warning("rerank_circuit_open_degrade_to_recall_order")
            return candidates[:final_k]
        try:
            ranked = await self.reranker.rerank(query, [chunk.text for chunk in candidates], top_n=final_k)
            self.breaker.record_success()
        except Exception:
            self.breaker.record_failure()
            logger.warning("rerank_failed_degrade_to_recall_order", exc_info=True)
            return candidates[:final_k]

        results: list[ScoredChunk] = []
        used: set[int] = set()
        for index, score in ranked:
            if 0 <= index < len(candidates) and index not in used and len(results) < final_k:
                used.add(index)
                results.append(candidates[index].model_copy(update={"score": float(score), "source": "rerank"}))
        if len(results) < final_k:
            for index, chunk in enumerate(candidates):
                if len(results) >= final_k:
                    break
                if index not in used:
                    used.add(index)
                    results.append(chunk.model_copy(update={"source": "rerank"}))
        return results
