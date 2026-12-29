from rag_service.domain.models import ChatMessage, ScoredChunk
from rag_service.generation.prompts import NO_ANSWER, build_context, build_messages


def make_chunk(index: int, text: str, file_name: str, score: float = 0.9) -> ScoredChunk:
    return ScoredChunk(
        id=f"c{index}",
        document_id="d1",
        chunk_index=index,
        text=text,
        score=score,
        metadata={"file_name": file_name},
        source="vector",
    )


def test_build_context_numbers_sources_and_truncates():
    chunks = [
        make_chunk(0, "第一段内容" * 5, "a.md", 0.95),
        make_chunk(1, "第二段内容" * 5, "b.md", 0.85),
        make_chunk(2, "第三段内容" * 5, "c.md", 0.75),
    ]
    context, sources = build_context(chunks, max_chars=45)
    assert context.startswith("[1] 来源：a.md")
    assert len(sources) >= 1
    assert sources[0].index == 1
    assert sources[0].chunk_id == "c0"
    assert sources[0].file_name == "a.md"
    assert sources[0].snippet.startswith("第一段内容")
    assert sum(len(block) for block in context.split("\n\n")) <= 60
    if len(sources) > 1:
        assert sources[1].index == 2


def test_build_context_empty():
    assert build_context([]) == ("", [])


def test_build_messages_with_history():
    history = [ChatMessage(role="user", content="上一问"), ChatMessage(role="assistant", content="上一答")]
    messages = build_messages("年假有几天", "[1] 来源：a.md\n年假五天", history=history)
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert "年假有几天" in messages[-1].content
    assert "[1] 来源：a.md" in messages[-1].content


def test_build_messages_without_context_instructs_no_answer():
    messages = build_messages("问题", "")
    assert len(messages) == 2
    assert NO_ANSWER in messages[-1].content
