"""Core RAG answer service supporting multiple retrieval modes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import AnswerResult, ChatMessage, ScoredChunk
from rag_service.domain.ports import ChatModel
from rag_service.generation.prompts import NO_ANSWER, build_context, build_messages
from rag_service.retrieval.fusion import dedupe_merge
from rag_service.retrieval.rewrite import QueryRewriteService

SUPPORTED_MODES = ("naive", "rewrite", "multi_query", "step_back", "decompose", "hybrid")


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
        if mode not in SUPPORTED_MODES:
            raise BadRequestError(f"Unknown chat mode: {mode}", details={"supported": list(SUPPORTED_MODES)})
        effective = question.strip()
        if mode in ("rewrite", "multi_query", "step_back", "decompose") or (mode == "hybrid" and history):
            effective = await self.rewriter.rewrite_standalone(effective, history)
        queries = [effective]
        if mode == "decompose":
            queries = await self.rewriter.decompose(effective)
        elif mode == "multi_query":
            queries = await self.rewriter.multi_query(effective)
        elif mode == "step_back":
            back = await self.rewriter.step_back(effective)
            if back and back != effective:
                queries = [effective, back]
        queries = list(dict.fromkeys(query.strip() for query in queries if query and query.strip())) or [effective]

        k = top_k or self.top_k
        resolved_threshold = self.threshold if threshold is None else threshold
        target_retriever = (
            self.hybrid_retriever if mode == "hybrid" and self.hybrid_retriever is not None else self.retriever
        )
        if len(queries) == 1:
            return effective, await target_retriever.retrieve(
                queries[0], top_k=k, threshold=resolved_threshold, filters=filters
            )
        result_lists = await asyncio.gather(
            *(
                self.retriever.retrieve(query, top_k=k, threshold=resolved_threshold, filters=filters)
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
        messages = build_messages(effective, context, history=history, max_history_turns=self.max_history_turns)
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
        messages = build_messages(effective, context, history=history, max_history_turns=self.max_history_turns)
        try:
            async for token in self.chat_model.stream_chat(messages):
                if token:
                    yield {"type": "token", "content": token}
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return
        yield {"type": "done", "mode": mode, "usage": {}}
