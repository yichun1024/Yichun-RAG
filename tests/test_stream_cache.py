"""Streaming answer cache tests: replay on hit, invalidation on ingest, metrics."""

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.generation.rag import RagService
from rag_service.infrastructure.cache import InMemoryCache
from rag_service.ingestion.pipeline import IngestionService
from rag_service.main import create_app
from rag_service.retrieval.vector import VectorRetriever
from tests.fakes import FakeChatModel, HashEmbedder, InMemoryRepository
from tests.helpers import fake_container

DOC_A = "差旅报销制度：出差报销必须提供发票，报销申请需在十五天内提交。"
DOC_B = "年假制度：入职满一年可享受五天年假，申请需提前三天提交。"


async def _collect(rag: RagService, question: str) -> tuple[list[dict], str]:
    events = [event async for event in rag.stream_answer(question, top_k=3, threshold=0.0)]
    text = "".join(str(event.get("content", "")) for event in events if event.get("type") == "token")
    return events, text


async def _build_rag():
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    cache = InMemoryCache()
    ingestion = IngestionService(repository=repository, embedder=embedder, chunk_size=40, chunk_overlap=5, cache=cache)
    await ingestion.ingest_bytes(DOC_A.encode(), "expense.md")
    chat = FakeChatModel(answer="报销必须提供发票 [1]。")
    rag = RagService(
        retriever=VectorRetriever(embedder=embedder, vector_store=repository),
        chat_model=chat,
        top_k=3,
        threshold=0.0,
        cache=cache,
    )
    return rag, chat, cache, ingestion


async def test_stream_answer_replays_from_cache_and_invalidates_on_ingest():
    rag, chat, cache, ingestion = await _build_rag()
    first_events, first_text = await _collect(rag, "报销需要什么材料？")
    assert first_events[0]["type"] == "sources"
    assert first_events[-1]["type"] == "done"
    assert first_text == "报销必须提供发票 [1]。"
    assert len(chat.calls) == 1
    assert len(cache.values) == 1

    second_events, second_text = await _collect(rag, "报销需要什么材料？")
    assert len(chat.calls) == 1
    assert second_text == first_text
    assert second_events[0].get("cached") is True
    assert second_events[0]["sources"]
    assert second_events[-1]["cached"] is True
    assert "".join(str(e.get("content", "")) for e in second_events if e["type"] == "token") == first_text

    await ingestion.ingest_bytes(DOC_B.encode(), "leave.md")
    _, third_text = await _collect(rag, "报销需要什么材料？")
    assert len(chat.calls) == 2
    assert third_text == first_text


async def test_failed_stream_is_not_cached():
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    cache = InMemoryCache()
    await IngestionService(
        repository=repository, embedder=embedder, chunk_size=40, chunk_overlap=5, cache=cache
    ).ingest_bytes(DOC_A.encode(), "expense.md")

    class FailingStreamModel(FakeChatModel):
        async def stream_chat(self, messages, **kwargs):
            yield "部分内容"
            raise RuntimeError("upstream broke")

    chat = FailingStreamModel()
    rag = RagService(
        retriever=VectorRetriever(embedder=embedder, vector_store=repository),
        chat_model=chat,
        top_k=3,
        threshold=0.0,
        cache=cache,
    )
    events = [event async for event in rag.stream_answer("报销需要什么材料？", top_k=3, threshold=0.0)]
    assert events[-1]["type"] == "error"
    assert cache.values == {}


def test_streaming_chat_records_metrics():
    container = fake_container(Settings(rag_top_k=3, rag_threshold=0.0), with_chat=True)
    with TestClient(create_app(container.settings, container=container)) as client:
        client.post("/api/v1/documents", files={"file": ("expense.txt", DOC_A.encode(), "text/plain")})
        response = client.post("/api/v1/chat", json={"question": "报销需要什么材料", "stream": True, "top_k": 3})
        metrics_text = client.get("/metrics").text
    assert response.status_code == 200
    assert "data:" in response.text
    assert "rag_retrieval_calls_total" in metrics_text
    assert "rag_llm_tokens_total" in metrics_text
    assert 'mode="naive"' in metrics_text
