"""Prompt templates and context assembly with citation numbering."""

from __future__ import annotations

from collections.abc import Sequence

from rag_service.domain.models import ChatMessage, ScoredChunk, SourceRef

NO_ANSWER = "没有找到相关信息"

SYSTEM_PROMPT = """你是严谨的企业知识库问答助手。请仅依据提供的参考资料回答用户问题，不要编造不存在的制度、数据或事实。
要求：
1. 引用参考资料时，在相关句子末尾标注来源编号，例如 [1][2]，编号必须来自给定的参考资料。
2. 如果参考资料不足以回答问题，请直接回答“没有找到相关信息”。
3. 使用简洁、准确的中文回答，必要时使用 Markdown 列表或表格。"""


def build_context(
    chunks: Sequence[ScoredChunk],
    *,
    max_chars: int = 8000,
) -> tuple[str, list[SourceRef]]:
    """Format retrieved chunks as numbered context; gracefully truncate to the character budget."""
    if not chunks:
        return "", []
    blocks: list[str] = []
    sources: list[SourceRef] = []
    used = 0
    for index, chunk in enumerate(chunks, start=1):
        body = chunk.text.strip()
        file_name = str(chunk.metadata.get("file_name", ""))
        header = f"[{index}] 来源：{file_name}\n" if file_name else f"[{index}]\n"
        remaining = max_chars - used - len(header)
        if remaining <= 0:
            break
        if len(body) > remaining:
            if sources and remaining < 50:
                break
            body = body[:remaining]
        block = header + body
        blocks.append(block)
        used += len(block) + 2
        sources.append(
            SourceRef(
                index=index,
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                file_name=file_name,
                score=float(chunk.score),
                snippet=chunk.text.strip()[:160],
            )
        )
        if used >= max_chars:
            break
    return "\n\n".join(blocks), sources


def build_messages(
    question: str,
    context: str,
    *,
    history: Sequence[ChatMessage] | None = None,
    max_history_turns: int = 6,
) -> list[ChatMessage]:
    messages: list[ChatMessage] = [ChatMessage(role="system", content=SYSTEM_PROMPT)]
    if history:
        trimmed = list(history)[-max_history_turns * 2 :]
        messages.extend(trimmed)
    user_content = (
        f"参考资料：\n{context}\n\n用户问题：{question}\n\n请基于以上参考资料回答问题，并在引用处标注来源编号。"
        if context
        else f"用户问题：{question}\n\n（没有检索到参考资料，请直接回答“没有找到相关信息”。）"
    )
    messages.append(ChatMessage(role="user", content=user_content))
    return messages
