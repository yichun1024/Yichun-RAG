"""Core RAG answer service."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from rag_service.domain.models import AnswerResult, ChatMessage, ScoredChunk
from rag_service.domain.ports import ChatModel
from rag_service.generation.prompts import NO_ANSWER, build_context, build_messages


class RagService:
    def __init__(
        self,
        *,
        retriever: Any,
        chat_model: ChatModel,
        top_k: int = 5,
        threshold: float = 0.35,
        max_context_chars: int = 8000,
        max_history_turns: int = 6,
    ) -> None:
        self.retriever = retriever
        self.chat_model = chat_model
        self.top_k = top_k
        self.threshold = threshold
        self.max_context_chars = max_context_chars
        self.max_history_turns = max_history_turns

    async def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        return await self.retriever.retrieve(
            question,
            top_k=top_k or self.top_k,
            threshold=self.threshold if threshold is None else threshold,
            filters=filters,
        )

    async def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        filters: dict[str, Any] | None = None,
        history: Sequence[ChatMessage] | None = None,
        mode: str = "naive",
    ) -> AnswerResult:
        chunks = await self.retrieve(question, top_k=top_k, threshold=threshold, filters=filters)
        if not chunks:
            return AnswerResult(answer=NO_ANSWER, sources=[], mode=mode)
        context, sources = build_context(chunks, max_chars=self.max_context_chars)
        messages = build_messages(question, context, history=history, max_history_turns=self.max_history_turns)
        result = await self.chat_model.chat(messages)
        return AnswerResult(
            answer=result.content.strip(),
            sources=sources,
            mode=mode,
            usage=result.usage,
        )

    async def stream_answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        filters: dict[str, Any] | None = None,
        history: Sequence[ChatMessage] | None = None,
        mode: str = "naive",
    ) -> AsyncIterator[dict[str, Any]]:
        chunks = await self.retrieve(question, top_k=top_k, threshold=threshold, filters=filters)
        if not chunks:
            yield {"type": "sources", "sources": [], "mode": mode}
            yield {"type": "token", "content": NO_ANSWER}
            yield {"type": "done", "mode": mode, "usage": {}}
            return
        context, sources = build_context(chunks, max_chars=self.max_context_chars)
        yield {
            "type": "sources",
            "sources": [source.model_dump(mode="json") for source in sources],
            "mode": mode,
        }
        messages = build_messages(question, context, history=history, max_history_turns=self.max_history_turns)
        try:
            async for token in self.chat_model.stream_chat(messages):
                if token:
                    yield {"type": "token", "content": token}
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return
        yield {"type": "done", "mode": mode, "usage": {}}
