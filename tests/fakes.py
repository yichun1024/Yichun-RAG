"""Test doubles for unit tests (no external services required)."""

from __future__ import annotations

import math
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

from rag_service.domain.models import (
    ChatMessage,
    ChatResult,
    Chunk,
    DocumentRecord,
    DocumentStatus,
    FeedbackRecord,
    FeedbackStats,
    ParsedDocument,
    ScoredChunk,
    utcnow,
)


def _tokens(text: str) -> list[str]:
    chars = re.findall(r"[\w\u4e00-\u9fff]", text.lower())
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return chars + bigrams * 2


def hash_embedding(text: str, dim: int = 768) -> list[float]:
    vector = [0.0] * dim
    tokens = _tokens(text)
    if not tokens:
        vector[0] = 1.0
        return vector
    for token in tokens:
        digest = abs(hash(token)) % dim
        vector[digest] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class HashEmbedder:
    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [hash_embedding(text, self.dim) for text in texts]


class FakeChatModel:
    def __init__(self, answer: str = "根据资料回答：这是测试答案 [1]") -> None:
        self.answer = answer
        self.calls: list[dict[str, Any]] = []
        self.rerank_calls: list[dict[str, Any]] = []

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        self.rerank_calls.append({"query": query, "documents": list(documents), "top_n": top_n})
        count = min(top_n, len(documents))
        return [(index, float(count - index)) for index in range(count)]

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        top_p: float = 0.8,
        max_tokens: int | None = None,
    ) -> ChatResult:
        self.calls.append({"messages": list(messages), "model": model})
        return ChatResult(content=self.answer, usage={"total_tokens": 10}, model=model or "fake-chat")

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        top_p: float = 0.8,
    ) -> AsyncIterator[str]:
        self.calls.append({"messages": list(messages), "stream": True, "model": model})
        for index in range(0, len(self.answer), 3):
            yield self.answer[index : index + 3]


class InMemoryRepository:
    def __init__(self) -> None:
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: dict[str, list[tuple[Chunk, list[float]]]] = {}
        self.feedback: list[FeedbackRecord] = []

    async def create(self, record: DocumentRecord) -> DocumentRecord:
        if any(doc.content_hash == record.content_hash for doc in self.documents.values()):
            raise ValueError("duplicate content hash")
        self.documents[record.id] = record.model_copy(deep=True)
        return record

    async def get(self, document_id: str) -> DocumentRecord | None:
        record = self.documents.get(document_id)
        return record.model_copy(deep=True) if record else None

    async def get_by_hash(self, content_hash: str) -> DocumentRecord | None:
        for record in self.documents.values():
            if record.content_hash == content_hash:
                return record.model_copy(deep=True)
        return None

    async def update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        record = self.documents.get(document_id)
        if record is None:
            return
        record.status = status
        record.error = error
        record.updated_at = utcnow()
        if metadata:
            record.metadata = {**record.metadata, **metadata}

    async def list_documents(self, *, offset: int = 0, limit: int = 20) -> list[DocumentRecord]:
        ordered = sorted(self.documents.values(), key=lambda doc: doc.created_at, reverse=True)
        return [doc.model_copy(deep=True) for doc in ordered[offset : offset + limit]]

    async def count_documents(self) -> int:
        return len(self.documents)

    async def delete(self, document_id: str) -> bool:
        self.chunks.pop(document_id, None)
        return self.documents.pop(document_id, None) is not None

    async def add_chunks(self, document_id: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("length mismatch")
        self.chunks[document_id] = [
            (chunk.model_copy(deep=True), list(vec)) for chunk, vec in zip(chunks, embeddings, strict=True)
        ]

    async def get_chunks(self, document_id: str, *, limit: int = 100) -> list[Chunk]:
        return [chunk.model_copy(deep=True) for chunk, _ in self.chunks.get(document_id, [])][:limit]

    @staticmethod
    def _matches(metadata: dict[str, Any], document_id: str, chunk_id: str, filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        for key, value in filters.items():
            if value is None:
                continue
            if key == "document_id" and document_id != str(value):
                return False
            if key == "chunk_id" and chunk_id != str(value):
                return False
            if key == "tags":
                tags = value if isinstance(value, list) else [value]
                existing = metadata.get("tags") or []
                if not all(tag in existing for tag in tags):
                    return False
            if key not in {"document_id", "chunk_id", "tags"} and str(metadata.get(key)) != str(value):
                return False
        return True

    async def search(
        self,
        embedding: list[float],
        *,
        top_k: int = 5,
        threshold: float = 0.0,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        scored: list[ScoredChunk] = []
        query_norm = math.sqrt(sum(v * v for v in embedding)) or 1.0
        for doc_id, entries in self.chunks.items():
            for chunk, vector in entries:
                if not self._matches(chunk.metadata, doc_id, chunk.id, filters):
                    continue
                norm = math.sqrt(sum(v * v for v in vector)) or 1.0
                score = sum(a * b for a, b in zip(embedding, vector, strict=False)) / (query_norm * norm)
                if score >= threshold:
                    scored.append(
                        ScoredChunk(
                            id=chunk.id,
                            document_id=doc_id,
                            chunk_index=chunk.chunk_index,
                            text=chunk.text,
                            score=score,
                            metadata=dict(chunk.metadata),
                            source="vector",
                        )
                    )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    async def delete_document(self, document_id: str) -> int:
        return len(self.chunks.pop(document_id, []))

    async def add_feedback(self, record: FeedbackRecord) -> FeedbackRecord:
        self.feedback.append(record.model_copy(deep=True))
        return record

    async def feedback_stats(self) -> FeedbackStats:
        up = sum(1 for item in self.feedback if item.rating == "up")
        down = sum(1 for item in self.feedback if item.rating == "down")
        total = up + down
        return FeedbackStats(total=total, up=up, down=down, up_rate=round(up / total, 4) if total else 0.0)

    async def delete_feedback(self, feedback_id: str) -> bool:
        before = len(self.feedback)
        self.feedback = [item for item in self.feedback if item.id != feedback_id]
        return len(self.feedback) < before


class ScriptedChatModel(FakeChatModel):
    """Chat model double that returns scripted responses in order."""

    def __init__(self, responses: Sequence[str]) -> None:
        super().__init__(answer="")
        self.responses = list(responses)

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        top_p: float = 0.8,
        max_tokens: int | None = None,
    ) -> ChatResult:
        self.calls.append({"messages": list(messages), "model": model})
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of responses")
        return ChatResult(content=self.responses.pop(0), usage={}, model=model or "scripted")


class FakeKeywordStore:
    """Simple keyword store using substring/token overlap for unit tests."""

    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}

    async def ensure_index(self) -> None:
        return None

    async def index_chunks(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            self.chunks[chunk.id] = chunk.model_copy(deep=True)

    async def search(self, query: str, *, top_k: int = 5, filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        terms = [term for term in re.findall(r"[\w\u4e00-\u9fff]+", query.lower()) if term]
        results: list[ScoredChunk] = []
        for chunk in self.chunks.values():
            if filters and not InMemoryRepository._matches(chunk.metadata, chunk.document_id, chunk.id, filters):
                continue
            text = chunk.text.lower()
            score = sum(text.count(term) for term in terms)
            if score > 0:
                results.append(
                    ScoredChunk(
                        id=chunk.id,
                        document_id=chunk.document_id,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        score=float(score),
                        metadata=dict(chunk.metadata),
                        source="keyword",
                    )
                )
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    async def delete_document(self, document_id: str) -> int:
        ids = [chunk_id for chunk_id, chunk in self.chunks.items() if chunk.document_id == document_id]
        for chunk_id in ids:
            del self.chunks[chunk_id]
        return len(ids)


class FakeReaderRegistry:
    """Registry double that returns preconfigured parsed documents per file name."""

    def __init__(self, mapping: dict[str, list[ParsedDocument]] | None = None) -> None:
        self.mapping = mapping or {}

    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        if file_name in self.mapping:
            return self.mapping[file_name]
        from rag_service.ingestion.readers import default_registry

        return default_registry().read(data, file_name)
