"""Core RAG answer service supporting multiple retrieval modes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

from rag_service.domain.models import AnswerResult, ChatMessage, ScoredChunk
from rag_service.domain.ports import ChatModel
from rag_service.generation.prompts import NO_ANSWER, build_context, build_messages
from rag_service.retrieval.fusion import dedupe_merge
from rag_service.retrieval.metadata import normalize_filters
from rag_service.retrieval.pipeline import PRESETS, QueryPlanner, get_preset
from rag_service.retrieval.rewrite import QueryRewriteService

SUPPORTED_MODES = tuple(PRESETS)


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
        rewriter: QueryRewriteService | None = None,
        hybrid_retriever: Any | None = None,
    ) -> None:
        self.retriever = retriever
        self.hybrid_retriever = hybrid_retriever
        self.chat_model = chat_model
        self.top_k = top_k
        self.threshold = threshold
        self.max_context_chars = max_context_chars
        self.max_history_turns = max_history_turns
        self.rewriter = rewriter or QueryRewriteService(chat_model)
        self.planner = QueryPlanner(self.rewriter)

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

    async def _retrieve_for_mode(
        self,
        question: str,
        *,
        mode: str,
        top_k: int | None,
        threshold: float | None,
        filters: dict[str, Any] | None,
        history: Sequence[ChatMessage] | None,
    ) -> tuple[str, list[ScoredChunk]]:
        preset = get_preset(mode)
        filters = normalize_filters(filters)
        effective, queries, use_hybrid = await self.planner.plan(question, preset=preset, history=history)
        k = top_k or self.top_k
        resolved_threshold = self.threshold if threshold is None else threshold
        target_retriever = self.hybrid_retriever if use_hybrid and self.hybrid_retriever is not None else self.retriever
        if len(queries) == 1:
            return effective, await target_retriever.retrieve(
                queries[0], top_k=k, threshold=resolved_threshold, filters=filters
            )
        result_lists = await asyncio.gather(
            *(
                target_retriever.retrieve(query, top_k=k, threshold=resolved_threshold, filters=filters)
                for query in queries
            )
        )
        return effective, dedupe_merge(result_lists, k)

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
        effective, chunks = await self._retrieve_for_mode(
            question,
            mode=mode,
            top_k=top_k,
            threshold=threshold,
            filters=filters,
            history=history,
        )
        if not chunks:
            return AnswerResult(answer=NO_ANSWER, sources=[], mode=mode)
        context, sources = build_context(chunks, max_chars=self.max_context_chars)
        messages = build_messages(
            effective,
            context,
            history=history,
            max_history_turns=self.max_history_turns,
            multimodal=get_preset(mode).multimodal,
        )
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
        effective, chunks = await self._retrieve_for_mode(
            question,
            mode=mode,
            top_k=top_k,
            threshold=threshold,
            filters=filters,
            history=history,
        )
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
        messages = build_messages(
            effective,
            context,
            history=history,
            max_history_turns=self.max_history_turns,
            multimodal=get_preset(mode).multimodal,
        )
        try:
            async for token in self.chat_model.stream_chat(messages):
                if token:
                    yield {"type": "token", "content": token}
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return
        yield {"type": "done", "mode": mode, "usage": {}}
