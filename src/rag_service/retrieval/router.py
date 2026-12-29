"""Query intent router: decide which retrieval backend should answer a question."""

from __future__ import annotations

from enum import StrEnum

from rag_service.core.logging import get_logger
from rag_service.domain.models import ChatMessage
from rag_service.domain.ports import ChatModel

logger = get_logger("rag_service.router")

ROUTE_PROMPT = """你需要判断用户的查询问题适合使用哪种数据库进行检索。
- 如果是语义相似性搜索、文档检索、内容推荐类问题，回答 VECTOR
- 如果是关系查询、知识图谱、实体关联类问题（例如“某导演还执导过哪些电影”），回答 GRAPH
- 如果是结构化数据查询、统计分析、精确匹配、SQL/表格类问题，回答 RELATIONAL
如果无法确定，回答 VECTOR。
只回答 VECTOR、GRAPH 或 RELATIONAL 中的一个单词，不要输出其他内容。

用户问题：{question}
"""


class QueryRoute(StrEnum):
    VECTOR = "VECTOR"
    GRAPH = "GRAPH"
    RELATIONAL = "RELATIONAL"


def parse_route(raw: str) -> QueryRoute:
    """Parse the model output defensively; anything ambiguous falls back to VECTOR."""
    text = (raw or "").strip().upper()
    first_line = text.splitlines()[0].strip("\"'`。. :：") if text else ""
    for route in (QueryRoute.VECTOR, QueryRoute.GRAPH, QueryRoute.RELATIONAL):
        if first_line == route.value:
            return route
    matches = [(text.find(route.value), route) for route in QueryRoute if route.value in text]
    matches = [item for item in matches if item[0] >= 0]
    if not matches:
        return QueryRoute.VECTOR
    matches.sort(key=lambda item: item[0])
    return matches[0][1]


class QueryRouter:
    def __init__(self, chat_model: ChatModel) -> None:
        self.chat_model = chat_model

    async def route(self, question: str) -> QueryRoute:
        if not question or not question.strip():
            return QueryRoute.VECTOR
        prompt = ROUTE_PROMPT.format(question=question.strip())
        try:
            result = await self.chat_model.chat(
                [ChatMessage(role="user", content=prompt)], temperature=0.0, max_tokens=16
            )
        except Exception:
            logger.warning("query_route_failed_fallback_vector", exc_info=True)
            return QueryRoute.VECTOR
        return parse_route(result.content)
