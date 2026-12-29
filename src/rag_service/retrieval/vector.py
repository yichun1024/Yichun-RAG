"""Vector retriever backed by an embedder and a VectorStore port."""

from __future__ import annotations

from typing import Any

from rag_service.domain.models import ScoredChunk
from rag_service.domain.ports import Embedder, VectorStore


class VectorRetriever:
    def __init__(self, *, embedder: Embedder, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        threshold: float = 0.35,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        if not query or not query.strip():
            return []
        vectors = await self.embedder.embed([query])
        if not vectors:
            return []
        return await self.vector_store.search(
            vectors[0],
            top_k=top_k,
            threshold=threshold,
            filters=filters,
        )
