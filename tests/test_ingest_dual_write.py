from rag_service.domain.models import DocumentStatus
from rag_service.ingestion.pipeline import IngestionService
from tests.fakes import FakeKeywordStore, HashEmbedder, InMemoryRepository

DOC = "差旅报销必须提供发票。差旅结束后十五天内提交报销申请。住宿标准为每晚六百元。"


class FailingKeywordStore:
    def __init__(self) -> None:
        self.ensure_calls = 0
        self.index_calls = 0

    async def ensure_index(self) -> None:
        self.ensure_calls += 1

    async def index_chunks(self, chunks) -> None:
        self.index_calls += 1
        raise RuntimeError("es unavailable")


async def test_dual_write_indexes_vector_and_keyword_stores():
    repo = InMemoryRepository()
    keyword = FakeKeywordStore()
    service = IngestionService(
        repository=repo, embedder=HashEmbedder(), keyword_store=keyword, chunk_size=40, chunk_overlap=5
    )
    result = await service.ingest_bytes(DOC.encode(), "policy.md")
    assert result.status == DocumentStatus.COMPLETED
    assert len(keyword.chunks) == result.chunk_count
    assert len(await repo.get_chunks(result.document_id)) == result.chunk_count
    record = await repo.get(result.document_id)
    assert record is not None and record.metadata["keyword_indexed"] is True

    duplicate = await service.ingest_bytes(DOC.encode(), "policy.md")
    assert duplicate.skipped is True
    assert len(keyword.chunks) == result.chunk_count

    hits = await keyword.search("发票", top_k=5)
    assert hits and hits[0].metadata["file_name"] == "policy.md"


async def test_keyword_failure_does_not_fail_ingestion_and_is_recorded():
    repo = InMemoryRepository()
    keyword = FailingKeywordStore()
    service = IngestionService(
        repository=repo, embedder=HashEmbedder(), keyword_store=keyword, chunk_size=40, chunk_overlap=5
    )
    result = await service.ingest_bytes(DOC.encode(), "policy.md")
    assert result.status == DocumentStatus.COMPLETED
    record = await repo.get(result.document_id)
    assert record is not None
    assert record.metadata["keyword_indexed"] is False
    assert keyword.index_calls == 2
    assert len(await repo.get_chunks(result.document_id)) == result.chunk_count


async def test_delete_removes_keyword_documents_too():
    repo = InMemoryRepository()
    keyword = FakeKeywordStore()
    service = IngestionService(
        repository=repo, embedder=HashEmbedder(), keyword_store=keyword, chunk_size=40, chunk_overlap=5
    )
    result = await service.ingest_bytes(DOC.encode(), "policy.md")
    assert await service.delete_document(result.document_id) is True
    assert keyword.chunks == {}
    assert await repo.get_chunks(result.document_id) == []
