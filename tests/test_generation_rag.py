from rag_service.generation.prompts import NO_ANSWER
from rag_service.generation.rag import RagService
from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.vector import VectorRetriever
from tests.fakes import FakeChatModel, HashEmbedder, InMemoryRepository

DOC = "差旅报销制度：员工出差产生的交通费和住宿费可以报销，报销时必须提供发票。报销申请需在出差结束后十五天内提交。"


async def make_rag(answer: str = "报销需要提供发票 [1]。") -> tuple[RagService, FakeChatModel, InMemoryRepository]:
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    ingestion = IngestionService(repository=repository, embedder=embedder, chunk_size=80, chunk_overlap=10)
    await ingestion.ingest_bytes(DOC.encode(), "expense.md")
    chat = FakeChatModel(answer=answer)
    service = RagService(
        retriever=VectorRetriever(embedder=embedder, vector_store=repository),
        chat_model=chat,
        top_k=3,
        threshold=0.05,
        max_context_chars=2000,
    )
    return service, chat, repository


async def test_answer_includes_sources_and_prompt_context():
    service, chat, _ = await make_rag()
    result = await service.answer("报销需要什么材料？")
    assert result.answer == "报销需要提供发票 [1]。"
    assert result.mode == "naive"
    assert result.sources
    assert result.sources[0].file_name == "expense.md"
    assert result.usage == {"total_tokens": 10}
    assert len(chat.calls) == 1
    last_message = chat.calls[0]["messages"][-1].content
    assert "参考资料" in last_message
    assert "差旅报销制度" in last_message
    assert "报销需要什么材料？" in last_message


async def test_answer_without_retrieval_skips_llm():
    service, chat, _ = await make_rag()
    result = await service.answer("量子计算机的原理是什么", threshold=0.999)
    assert result.answer == NO_ANSWER
    assert result.sources == []
    assert chat.calls == []


async def test_answer_passes_history_and_filters():
    service, chat, _ = await make_rag()
    history = [{"role": "user", "content": "上一问"}, {"role": "assistant", "content": "上一答"}]
    from rag_service.domain.models import ChatMessage

    result = await service.answer(
        "报销需要什么材料？",
        history=[ChatMessage(**item) for item in history],
        filters={"file_name": "expense.md"},
    )
    assert result.sources
    roles = [message.role for message in chat.calls[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
