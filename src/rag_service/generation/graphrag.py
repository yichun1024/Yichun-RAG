"""GraphRAG question answering over the knowledge graph."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from rag_service.domain.models import ChatMessage
from rag_service.domain.ports import ChatModel

GRAPH_SYSTEM_PROMPT = "你是一个电影知识助手，请严格根据给定上下文回答问题。如果上下文没有足够信息，请回答“我不知道”。"


class GraphAnswer(BaseModel):
    movie_name: str
    answer: str
    context: str = ""
    usage: dict[str, Any] = Field(default_factory=dict)


class GraphRagService:
    def __init__(self, graph_store: Any, chat_model: ChatModel) -> None:
        self.graph_store = graph_store
        self.chat_model = chat_model

    async def init_demo(self) -> dict[str, int]:
        result: dict[str, int] = await self.graph_store.load_demo()
        return result

    async def ask(self, movie_name: str) -> GraphAnswer:
        movie = movie_name.strip()
        context = await self.graph_store.get_director_movies_context(movie)
        return await self._answer_with_context(movie, f"{movie}的导演还执导过哪些电影？", context)

    async def answer_question(self, question: str) -> GraphAnswer:
        text = question.strip()
        context = await self.graph_store.get_context_for_question(text)
        return await self._answer_with_context(text, text, context)

    async def _answer_with_context(self, label: str, question: str, context: str) -> GraphAnswer:
        if not context:
            return GraphAnswer(movie_name=label, answer=f"知识图谱中没有找到与“{label}”相关的信息。", context="")
        messages = [
            ChatMessage(role="system", content=GRAPH_SYSTEM_PROMPT),
            ChatMessage(role="user", content=f"上下文：\n{context}\n\n问题：{question}\n回答："),
        ]
        result = await self.chat_model.chat(messages, temperature=0.0)
        return GraphAnswer(movie_name=label, answer=result.content.strip(), context=context, usage=result.usage)
