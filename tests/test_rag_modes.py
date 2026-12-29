import pytest

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import ChatMessage, ScoredChunk
from rag_service.generation.rag import RagService
from tests.fakes import ScriptedChatModel


def make_chunks() -> list[ScoredChunk]:
    return [
        ScoredChunk(
            id="c1",
            document_id="d1",
            chunk_index=0,
            text="入职满一年有 5 天年假。",
            score=0.9,
            metadata={"file_name": "a.md"},
        ),
        ScoredChunk(
            id="c2",
            document_id="d1",
            chunk_index=1,
            text="年假申请需提前 3 天提交。",
            score=0.8,
            metadata={"file_name": "a.md"},
        ),
        ScoredChunk(
            id="c3",
            document_id="d2",
            chunk_index=0,
            text="差旅报销需要发票。",
            score=0.7,
            metadata={"file_name": "b.md"},
        ),
    ]


class RecordingRetriever:
    def __init__(self, chunks: list[ScoredChunk]) -> None:
        self.chunks = chunks
        self.queries: list[str] = []

    async def retrieve(self, query, *, top_k=5, threshold=0.0, filters=None):
        self.queries.append(query)
        return list(self.chunks)[:top_k]


def make_service(responses: list[str], top_k: int = 3) -> tuple[RagService, RecordingRetriever, ScriptedChatModel]:
    retriever = RecordingRetriever(make_chunks())
    chat = ScriptedChatModel(responses)
    service = RagService(retriever=retriever, chat_model=chat, top_k=top_k, threshold=0.05)
    return service, retriever, chat


async def test_rewrite_mode_rewrites_with_history_and_retrieves_once():
    chat_responses = ["入职满一年的员工年假有几天？", "5 天 [1]"]
    service, retriever, chat = make_service(chat_responses)
    history = [ChatMessage(role="user", content="年假有几天？"), ChatMessage(role="assistant", content="看入职年限。")]
    result = await service.answer("那它有几天？", mode="rewrite", history=history)
    assert result.mode == "rewrite"
    assert retriever.queries == ["入职满一年的员工年假有几天？"]
    assert result.sources[0].index == 1
    assert "参考资料" in chat.calls[1]["messages"][-1].content


async def test_multi_query_mode_retrieves_variants_and_dedupes_results():
    service, retriever, _ = make_service(['["年假天数", "年假申请"]', "回答 [1]"])
    result = await service.answer("年假怎么申请", mode="multi_query", top_k=2)
    assert retriever.queries == ["年假怎么申请", "年假天数", "年假申请"]
    assert len(result.sources) == 2
    assert len({source.chunk_id for source in result.sources}) == 2
    assert result.mode == "multi_query"


async def test_step_back_mode_retrieves_original_and_abstract_question():
    service, retriever, _ = make_service(["企业假期管理的核心原则是什么？", "回答"])
    await service.answer("年假怎么申请", mode="step_back")
    assert retriever.queries == ["年假怎么申请", "企业假期管理的核心原则是什么？"]


async def test_decompose_mode_retrieves_each_subquery():
    service, retriever, _ = make_service(['["年假有几天", "年假怎么申请"]', "综合回答"])
    await service.answer("年假有几天，怎么申请？", mode="decompose")
    assert retriever.queries == ["年假有几天", "年假怎么申请"]


async def test_naive_mode_does_not_rewrite_even_with_history():
    service, retriever, chat = make_service(["直接回答"])
    history = [ChatMessage(role="user", content="上一问")]
    result = await service.answer("当前问题", mode="naive", history=history)
    assert retriever.queries == ["当前问题"]
    assert len(chat.calls) == 1
    assert result.sources


async def test_unknown_mode_raises_bad_request():
    service, _, _ = make_service(["x"])
    with pytest.raises(BadRequestError):
        await service.answer("hi", mode="nonsense")


async def test_stream_answer_with_multi_query_emits_sources_and_done():
    service, retriever, _ = make_service(['["变体1"]'])
    events = [event async for event in service.stream_answer("问题", mode="multi_query")]
    assert events[0]["type"] == "sources"
    assert events[-1]["type"] == "done"
    assert retriever.queries == ["问题", "变体1"]
