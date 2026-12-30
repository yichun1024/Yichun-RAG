"""Core RAG answer service supporting multiple retrieval modes."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from rag_service.core.exceptions import BadRequestError
from rag_service.core.guard import detect_injection, sanitize_question
from rag_service.core.logging import get_logger
from rag_service.domain.models import AnswerResult, ChatMessage, ScoredChunk
from rag_service.domain.ports import ChatModel
from rag_service.generation.citations import validate_citations
from rag_service.generation.prompts import NO_ANSWER, build_context, build_messages
from rag_service.retrieval.fusion import dedupe_merge
from rag_service.retrieval.metadata import normalize_filters
from rag_service.retrieval.pipeline import PRESETS, QueryPlanner, get_preset
from rag_service.retrieval.rewrite import QueryRewriteService

SUPPORTED_MODES = tuple(PRESETS)

logger = get_logger("rag_service.rag")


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
        cache: Any | None = None,
        cache_ttl: int = 3600,
        citation_enabled: bool = True,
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
        self.cache = cache
        self.cache_ttl = cache_ttl
        self.citation_enabled = citation_enabled

    @staticmethod
    def _sanitize(question: str) -> str:
        cleaned = sanitize_question(question)
        if not cleaned:
            raise BadRequestError("Question is empty after sanitization")
        flags = detect_injection(cleaned)
        if flags:
            logger.warning("possible_prompt_injection", flags=flags, source="question")
        return cleaned

    async def _cache_key(
        self,
        question: str,
        *,
        mode: str,
        top_k: int,
        threshold: float,
        filters: dict[str, Any] | None,
        history: Sequence[ChatMessage] | None,
    ) -> str:
        version = 0
        if self.cache is not None:
            version = await self.cache.get_version("corpus")
        payload = {
            "q": question,
            "mode": mode,
            "top_k": top_k,
            "threshold": threshold,
            "filters": filters or {},
            "history": [message.model_dump() for message in history] if history else [],
            "corpus_version": version,
        }
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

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
        question = self._sanitize(question)
        cache_key: str | None = None
        if self.cache is not None:
            try:
                cache_key = await self._cache_key(
                    question,
                    mode=mode,
                    top_k=top_k or self.top_k,
                    threshold=self.threshold if threshold is None else threshold,
                    filters=filters,
                    history=history,
                )
                cached = await self.cache.get(cache_key)
                if cached:
                    return AnswerResult.model_validate_json(cached)
            except Exception:
                logger.warning("response_cache_read_failed", exc_info=True)
                cache_key = None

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
        context_flags = detect_injection(context)
        if context_flags:
            logger.warning("possible_prompt_injection", flags=context_flags, source="context")
        messages = build_messages(
            effective,
            context,
            history=history,
            max_history_turns=self.max_history_turns,
            multimodal=get_preset(mode).multimodal,
        )
        result = await self.chat_model.chat(messages)
        answer_text = result.content.strip()
        report = None
        if self.citation_enabled:
            answer_text, report = validate_citations(answer_text, len(sources))
        answer = AnswerResult(
            answer=answer_text,
            sources=sources,
            mode=mode,
            usage=result.usage,
            citation_report=report,
        )
        if self.cache is not None and cache_key is not None:
            try:
                await self.cache.set(cache_key, answer.model_dump_json(), ttl=self.cache_ttl)
            except Exception:
                logger.warning("response_cache_write_failed", exc_info=True)
        return answer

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
        question = self._sanitize(question)
        cache_key: str | None = None
        if self.cache is not None:
            try:
                cache_key = await self._cache_key(
                    question,
                    mode=mode,
                    top_k=top_k or self.top_k,
                    threshold=self.threshold if threshold is None else threshold,
                    filters=filters,
                    history=history,
                )
                cached = await self.cache.get(cache_key)
                if cached:
                    replay = AnswerResult.model_validate_json(cached)
                    yield {
                        "type": "sources",
                        "sources": [source.model_dump(mode="json") for source in replay.sources],
                        "mode": mode,
                        "cached": True,
                    }
                    for start in range(0, len(replay.answer), 24):
                        yield {"type": "token", "content": replay.answer[start : start + 24]}
                    yield {"type": "done", "mode": mode, "usage": replay.usage, "cached": True}
                    return
            except Exception:
                logger.warning("response_cache_read_failed", exc_info=True)
                cache_key = None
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
        parts: list[str] = []
        try:
            async for token in self.chat_model.stream_chat(messages):
                if token:
                    parts.append(token)
                    yield {"type": "token", "content": token}
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return
        full_text = "".join(parts)
        if self.cache is not None and cache_key is not None and full_text.strip():
            try:
                buffered = AnswerResult(answer=full_text, sources=sources, mode=mode)
                await self.cache.set(cache_key, buffered.model_dump_json(), ttl=self.cache_ttl)
            except Exception:
                logger.warning("response_cache_write_failed", exc_info=True)
        yield {"type": "done", "mode": mode, "usage": {}}
