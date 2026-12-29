"""Query understanding: history-aware rewrite, decomposition, diversification and step-back prompting."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from rag_service.core.logging import get_logger
from rag_service.domain.models import ChatMessage
from rag_service.domain.ports import ChatModel

logger = get_logger("rag_service.rewrite")

REWRITE_PROMPT = """你是一个查询改写专家。请根据对话历史，把用户的最新问题改写为一个不依赖上下文、语义完整、适合检索的独立问题。
要求：保留原意，补全指代和省略信息，不要回答问题，不要添加解释，只输出改写后的问题。

对话历史：
{history}

用户最新问题：{question}

改写后的独立问题："""

DECOMPOSE_PROMPT = """# 角色
你是一名专业的查询逻辑分析专家。

# 任务
将给定的“用户原始问题”分解为一系列相互独立、逻辑清晰，且可单独用于检索的子查询列表。
你的输出必须是一个标准的 JSON 字符串数组。

# 用户原始问题
{question}

# 输出格式要求 (JSON Array)
["子查询1", "子查询2", "子查询3"]

请直接输出 JSON 数组，不要包含解释或多余的文字。"""

DIVERSIFY_PROMPT = """# 角色
你是一名专业的语义扩展专家。

# 任务
为给定的“原始问题”生成 {count} 个语义相同但措辞不同、且利于检索的查询变体，以提高检索的召回率。
你的输出必须是一个标准的 JSON 字符串数组。

# 原始问题
{question}

# 输出格式要求 (JSON Array)
["变体1", "变体2", "变体3"]

请直接输出 JSON 数组，不要包含解释或多余的文字。"""

STEP_BACK_PROMPT = """你是一个擅长抽象思维和原理推理的专家。
请根据用户提出的具体问题，先“后退一步”，将其转化为一个更通用、更本质、更聚焦于背后原理或概念的问题。
不要回答问题，不要解释，只输出改写后的“后退问题”。

原始问题：{question}

后退问题："""


def parse_json_list(raw: str, *, fallback: list[str] | None = None) -> list[str]:
    """Parse a JSON string array from LLM output, tolerating code fences and surrounding prose."""
    if not raw:
        return list(fallback or [])
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, list):
            values = [str(item).strip() for item in data if isinstance(item, (str, int, float)) and str(item).strip()]
            if values:
                return values
    return list(fallback or [])


def clean_single_line(raw: str) -> str:
    text = raw.strip().strip("\"'“”")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    for prefix in ("改写后的独立问题：", "改写后的问题：", "后退问题：", "问题："):
        if lines[0].startswith(prefix):
            lines[0] = lines[0][len(prefix) :].strip()
    return lines[0].strip("\"'“”")


class QueryRewriteService:
    def __init__(self, chat_model: ChatModel) -> None:
        self.chat_model = chat_model

    @staticmethod
    def format_history(history: Sequence[ChatMessage], max_turns: int = 6) -> str:
        recent = list(history)[-max_turns * 2 :]
        lines = []
        for message in recent:
            speaker = "用户" if message.role == "user" else "助手"
            lines.append(f"{speaker}：{message.content}")
        return "\n".join(lines)

    async def _chat_text(self, prompt: str) -> str:
        result = await self.chat_model.chat([ChatMessage(role="user", content=prompt)], temperature=0.0)
        return result.content.strip()

    async def rewrite_standalone(self, question: str, history: Sequence[ChatMessage] | None) -> str:
        if not question.strip():
            return ""
        if not history:
            return question.strip()
        prompt = REWRITE_PROMPT.format(history=self.format_history(history), question=question)
        try:
            rewritten = clean_single_line(await self._chat_text(prompt))
        except Exception:
            logger.warning("query_rewrite_failed", exc_info=True)
            return question.strip()
        return rewritten or question.strip()

    async def decompose(self, question: str) -> list[str]:
        prompt = DECOMPOSE_PROMPT.format(question=question)
        try:
            raw = await self._chat_text(prompt)
        except Exception:
            logger.warning("query_decompose_failed", exc_info=True)
            return [question]
        return parse_json_list(raw, fallback=[question])

    async def diversify(self, question: str, count: int = 3) -> list[str]:
        prompt = DIVERSIFY_PROMPT.format(question=question, count=count)
        try:
            raw = await self._chat_text(prompt)
        except Exception:
            logger.warning("query_diversify_failed", exc_info=True)
            return []
        variants = parse_json_list(raw, fallback=[])
        deduped: list[str] = []
        for variant in variants:
            if variant != question and variant not in deduped:
                deduped.append(variant)
        return deduped[:count]

    async def step_back(self, question: str) -> str:
        prompt = STEP_BACK_PROMPT.format(question=question)
        try:
            rewritten = clean_single_line(await self._chat_text(prompt))
        except Exception:
            logger.warning("query_step_back_failed", exc_info=True)
            return question
        return rewritten or question

    async def multi_query(self, question: str, count: int = 3) -> list[str]:
        variants = await self.diversify(question, count=count)
        queries = [question]
        for variant in variants:
            if variant not in queries:
                queries.append(variant)
        return queries
