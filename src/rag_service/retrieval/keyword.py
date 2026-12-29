"""Keyword retriever adapter exposing the common `retrieve` interface."""

from __future__ import annotations

from typing import Any

from rag_service.domain.models import ScoredChunk
from rag_service.domain.ports import KeywordStore


class KeywordRetriever:
    def __init__(self, keyword_store: KeywordStore) -> None:
        self.keyword_store = keyword_store

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        if not query or not query.strip():
            return []
        return await self.keyword_store.search(query, top_k=top_k, filters=filters)
