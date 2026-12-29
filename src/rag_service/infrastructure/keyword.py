"""Elasticsearch keyword store with an IK-friendly index template."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from elasticsearch import AsyncElasticsearch, helpers

from rag_service.core.exceptions import UpstreamError
from rag_service.domain.models import Chunk, ScoredChunk

INDEX_SETTINGS: dict[str, Any] = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "analysis": {
            "filter": {"zh_stop": {"type": "stop", "stopwords": "_chinese_"}},
            "analyzer": {
                "ik_max": {"type": "custom", "tokenizer": "ik_max_word", "filter": ["lowercase", "zh_stop"]},
                "ik_smart": {"type": "custom", "tokenizer": "ik_smart", "filter": ["lowercase", "zh_stop"]},
            },
        },
    },
    "mappings": {
        "properties": {
            "chunk_id": {"type": "keyword"},
            "document_id": {"type": "keyword"},
            "chunk_index": {"type": "integer"},
            "content": {
                "type": "text",
                "analyzer": "ik_max",
                "search_analyzer": "ik_smart",
                "fields": {"smart": {"type": "text", "analyzer": "ik_smart"}},
            },
            "metadata": {
                "type": "object",
                "dynamic_templates": [
                    {
                        "metadata_strings": {
                            "match_mapping_type": "string",
                            "mapping": {"type": "keyword", "ignore_above": 512},
                        }
                    }
                ],
            },
        }
    },
}


def build_es_filters(filters: dict[str, Any] | None) -> list[dict[str, Any]]:
    clauses: list[dict[str, Any]] = []
    if not filters:
        return clauses
    for key, value in filters.items():
        if value is None:
            continue
        if key == "document_id":
            clauses.append({"term": {"document_id": str(value)}})
        elif key == "chunk_id":
            clauses.append({"term": {"chunk_id": str(value)}})
        elif key == "tags":
            tags = value if isinstance(value, list) else [value]
            clauses.extend({"term": {"metadata.tags": str(tag)}} for tag in tags)
        else:
            clauses.append({"term": {f"metadata.{key}": str(value)}})
    return clauses


class ElasticsearchKeywordStore:
    def __init__(
        self,
        *,
        url: str,
        index_name: str = "rag_chunks",
        client: AsyncElasticsearch | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.index_name = index_name
        self.timeout = timeout
        self._owns_client = client is None
        self.client = client or AsyncElasticsearch(hosts=[url], request_timeout=timeout)

    async def close(self) -> None:
        if self._owns_client:
            await self.client.close()

    async def ensure_index(self) -> None:
        exists = await self.client.indices.exists(index=self.index_name)
        if exists:
            return
        await self.client.indices.create(index=self.index_name, **INDEX_SETTINGS)

    async def index_chunks(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        actions: list[dict[str, Any]] = [
            {
                "_index": self.index_name,
                "_id": chunk.id,
                "_source": {
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.text,
                    "metadata": chunk.metadata,
                },
            }
            for chunk in chunks
        ]
        try:
            await helpers.async_bulk(self.client, actions, refresh="wait_for")
        except Exception as exc:
            raise UpstreamError("Elasticsearch bulk indexing failed", details={"error": str(exc)}) from exc

    async def search(self, query: str, *, top_k: int = 5, filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        if not query.strip():
            return []
        filter_clauses = build_es_filters(filters)
        bool_query: dict[str, Any] = {"must": [{"match": {"content": {"query": query}}}], "filter": filter_clauses}
        response = await self.client.search(
            index=self.index_name,
            size=top_k,
            query={"bool": bool_query},
        )
        results: list[ScoredChunk] = []
        for hit in (response.get("hits") or {}).get("hits") or []:
            source = hit.get("_source") or {}
            results.append(
                ScoredChunk(
                    id=str(source.get("chunk_id") or hit.get("_id", "")),
                    document_id=str(source.get("document_id", "")),
                    chunk_index=int(source.get("chunk_index", 0)),
                    text=str(source.get("content", "")),
                    score=float(hit.get("_score") or 0.0),
                    metadata=dict(source.get("metadata") or {}),
                    source="keyword",
                )
            )
        return results

    async def delete_document(self, document_id: str) -> int:
        response = await self.client.delete_by_query(
            index=self.index_name,
            query={"term": {"document_id": document_id}},
            refresh=True,
            conflicts="proceed",
        )
        return int(response.get("deleted", 0))
