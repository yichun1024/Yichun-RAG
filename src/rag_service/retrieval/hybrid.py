"""Hybrid retriever: vector recall + keyword recall fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import asyncio
from typing import Any

from rag_service.core.exceptions import UpstreamError
from rag_service.core.logging import get_logger
from rag_service.core.resilience import CircuitBreaker
from rag_service.domain.models import ScoredChunk
from rag_service.domain.ports import Embedder, KeywordStore, VectorStore
from rag_service.retrieval.fusion import rrf_fuse

logger = get_logger("rag_service.hybrid")


class HybridRetriever:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        top_k: int = 5,
        threshold: float = 0.35,
        candidate_k: int = 20,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        keyword_weight: float = 1.0,
        vector_breaker: CircuitBreaker | None = None,
        keyword_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self.top_k = top_k
        self.threshold = threshold
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        self.vector_breaker = vector_breaker or CircuitBreaker("vector_store", failure_threshold=5)
        self.keyword_breaker = keyword_breaker or CircuitBreaker("keyword_store", failure_threshold=5)

    async def _vector_search(
        self, query: str, candidate_k: int, threshold: float, filters: dict[str, Any] | None
    ) -> list[ScoredChunk]:
        if not self.vector_breaker.allow_request():
            raise RuntimeError("vector circuit breaker is open")
        try:
            vectors = await self.embedder.embed([query])
            results = (
                await self.vector_store.search(vectors[0], top_k=candidate_k, threshold=threshold, filters=filters)
                if vectors
                else []
            )
            self.vector_breaker.record_success()
            return results
        except Exception:
            self.vector_breaker.record_failure()
            raise

    async def _keyword_search(self, query: str, candidate_k: int, filters: dict[str, Any] | None) -> list[ScoredChunk]:
        if not self.keyword_breaker.allow_request():
            raise RuntimeError("keyword circuit breaker is open")
        try:
            results = await self.keyword_store.search(query, top_k=candidate_k, filters=filters)
            self.keyword_breaker.record_success()
            return results
        except Exception:
            self.keyword_breaker.record_failure()
            raise

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        if not query or not query.strip():
            return []
        final_k = top_k or self.top_k
        candidate_k = max(self.candidate_k, final_k)
        resolved_threshold = self.threshold if threshold is None else threshold
        vector_result, keyword_result = await asyncio.gather(
            self._vector_search(query, candidate_k, resolved_threshold, filters),
            self._keyword_search(query, candidate_k, filters),
            return_exceptions=True,
        )
        errors: list[Exception] = []
        vector_hits: list[ScoredChunk] = []
        keyword_hits: list[ScoredChunk] = []
        if isinstance(vector_result, BaseException):
            errors.append(vector_result if isinstance(vector_result, Exception) else Exception(str(vector_result)))
            logger.warning("vector_recall_failed", error=str(vector_result))
        else:
            vector_hits = vector_result
        if isinstance(keyword_result, BaseException):
            errors.append(keyword_result if isinstance(keyword_result, Exception) else Exception(str(keyword_result)))
            logger.warning("keyword_recall_failed", error=str(keyword_result))
        else:
            keyword_hits = keyword_result
        if len(errors) == 2:
            raise UpstreamError("Hybrid retrieval failed: both vector and keyword recall failed") from errors[0]

        lookup: dict[str, ScoredChunk] = {}
        for chunk in keyword_hits:
            lookup.setdefault(chunk.id, chunk)
        for chunk in vector_hits:
            lookup[chunk.id] = chunk
        fused = rrf_fuse(
            [[hit.id for hit in vector_hits], [hit.id for hit in keyword_hits]],
            lookup,
            top_k=final_k,
            k=self.rrf_k,
            weights=[self.vector_weight, self.keyword_weight],
        )
        return [chunk.model_copy(update={"source": "hybrid"}) for chunk in fused]
