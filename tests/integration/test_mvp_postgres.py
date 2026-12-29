"""MVP integration test against local PostgreSQL + pgvector (skipped if unreachable)."""

import uuid

import pytest

from rag_service.generation.rag import RagService
from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.vector import VectorRetriever
from tests.fakes import FakeChatModel, HashEmbedder

pytestmark = pytest.mark.integration

DOC = (
    "# 差旅制度\n差旅报销必须提供发票，并在出差结束后十五天内提交申请。"
    "住宿标准：一线城市每晚六百元，其他城市每晚四百元。"
)


async def test_mvp_pipeline_with_postgres(pg_repository):
    embedder = HashEmbedder()
    ingestion = IngestionService(repository=pg_repository, embedder=embedder, chunk_size=60, chunk_overlap=10)
    result = await ingestion.ingest_bytes(DOC.encode(), f"mvp-{uuid.uuid4().hex[:8]}.md")
    try:
        assert result.chunk_count >= 1
        retriever = VectorRetriever(embedder=embedder, vector_store=pg_repository)
        rag = RagService(retriever=retriever, chat_model=FakeChatModel(), top_k=3, threshold=0.05)
        answer = await rag.answer("报销需要什么材料？")
        assert answer.sources
        assert answer.sources[0].document_id == result.document_id
        hits = await retriever.retrieve(
            "住宿标准是多少", top_k=5, threshold=0.01, filters={"document_id": result.document_id}
        )
        assert hits
        assert any("六百元" in hit.text for hit in hits)
    finally:
        await ingestion.delete_document(result.document_id)
    assert await pg_repository.get(result.document_id) is None
