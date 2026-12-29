"""Unified ask service: route a question to vector/graph/relational backends with fallback."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from rag_service.core.logging import get_logger
from rag_service.domain.models import ChatMessage, SourceRef
from rag_service.retrieval.router import QueryRoute

logger = get_logger("rag_service.ask")


class AskResult(BaseModel):
    question: str
    route: str
    answer: str
    mode: str | None = None
    sources: list[SourceRef] = Field(default_factory=list)
    graph_context: str | None = None
    sql_result: dict[str, Any] | None = None
    fallback: bool = False
    usage: dict[str, Any] = Field(default_factory=dict)


class AskService:
    def __init__(
        self,
        *,
        query_router: Any,
        rag_service: Any,
        graph_rag_service: Any = None,
        text2sql_service: Any = None,
    ) -> None:
        self.query_router = query_router
        self.rag_service = rag_service
        self.graph_rag_service = graph_rag_service
        self.text2sql_service = text2sql_service

    async def _vector_answer(
        self,
        question: str,
        *,
        mode: str,
        top_k: int | None,
        threshold: float | None,
        filters: dict[str, Any] | None,
        history: Sequence[ChatMessage] | None,
        route: str,
        fallback: bool,
    ) -> AskResult:
        result = await self.rag_service.answer(
            question, mode=mode, top_k=top_k, threshold=threshold, filters=filters, history=history
        )
        return AskResult(
            question=question,
            route=route,
            answer=result.answer,
            mode=result.mode,
            sources=result.sources,
            usage=result.usage,
            fallback=fallback,
        )

    async def ask(
        self,
        question: str,
        *,
        mode: str = "naive",
        top_k: int | None = None,
        threshold: float | None = None,
        filters: dict[str, Any] | None = None,
        history: Sequence[ChatMessage] | None = None,
    ) -> AskResult:
        decision = await self.query_router.route(question)

        async def vector_fallback() -> AskResult:
            return await self._vector_answer(
                question,
                mode=mode,
                top_k=top_k,
                threshold=threshold,
                filters=filters,
                history=history,
                route=QueryRoute.VECTOR.value,
                fallback=True,
            )

        if decision == QueryRoute.GRAPH and self.graph_rag_service is not None:
            try:
                graph_answer = await self.graph_rag_service.answer_question(question)
                return AskResult(
                    question=question,
                    route=QueryRoute.GRAPH.value,
                    answer=graph_answer.answer,
                    graph_context=graph_answer.context,
                    usage=graph_answer.usage,
                )
            except Exception:
                logger.warning("graph_answer_failed_fallback_vector", exc_info=True)
                return await vector_fallback()
        if decision == QueryRoute.RELATIONAL and self.text2sql_service is not None:
            try:
                sql_answer = await self.text2sql_service.answer(question)
                rows = sql_answer.rows
                answer_text = f"查询成功，返回 {len(rows)} 条结果。"
                return AskResult(
                    question=question,
                    route=QueryRoute.RELATIONAL.value,
                    answer=answer_text,
                    sql_result={"sql": sql_answer.sql, "columns": sql_answer.columns, "rows": rows},
                )
            except Exception:
                logger.warning("sql_answer_failed_fallback_vector", exc_info=True)
                return await vector_fallback()
        return await self._vector_answer(
            question,
            mode=mode,
            top_k=top_k,
            threshold=threshold,
            filters=filters,
            history=history,
            route=QueryRoute.VECTOR.value,
            fallback=False,
        )
