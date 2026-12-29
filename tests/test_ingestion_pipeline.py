import pytest

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import DocumentStatus
from rag_service.ingestion.pipeline import IngestionService, estimate_tokens
from tests.fakes import HashEmbedder, InMemoryRepository

SAMPLE = (
    "# 产品手册\n"
    "第一段：系统支持文档上传和解析。第二段：系统支持向量检索和关键词检索。"
    "第三段：所有回答都会附带引用来源。第四段：管理员可以删除指定文档。"
)


def make_service(repository=None, embedder=None, **kwargs):
    repository = repository or InMemoryRepository()
    embedder = embedder or HashEmbedder()
    return IngestionService(repository=repository, embedder=embedder, **kwargs), repository, embedder


def test_estimate_tokens_counts_cjk_and_words():
    assert estimate_tokens("你好 world 123") == 4
    assert estimate_tokens("") == 1


async def test_ingest_bytes_end_to_end():
    service, repo, embedder = make_service(splitter="overlap", chunk_size=30, chunk_overlap=5)
    result = await service.ingest_bytes(SAMPLE.encode(), "manual.md")
    assert result.status == DocumentStatus.COMPLETED
    assert result.skipped is False
    assert result.chunk_count >= 2
    assert len(embedder.calls) == 1
    assert len(embedder.calls[0]) == result.chunk_count

    record = await repo.get(result.document_id)
    assert record is not None
    assert record.status == DocumentStatus.COMPLETED
    assert record.metadata["chunk_count"] == result.chunk_count
    assert record.metadata["splitter"] == "overlap"
    assert record.file_name == "manual.md"

    chunks = await repo.get_chunks(result.document_id)
    assert [chunk.chunk_index for chunk in chunks] == list(range(result.chunk_count))
    assert all(chunk.metadata["file_name"] == "manual.md" for chunk in chunks)
    assert all(chunk.metadata["doc_type"] == "markdown" for chunk in chunks)
    assert all(chunk.token_count > 0 for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)


async def test_ingest_is_idempotent_by_content_hash():
    service, repo, embedder = make_service()
    data = SAMPLE.encode()
    first = await service.ingest_bytes(data, "manual.md")
    second = await service.ingest_bytes(data, "manual-renamed.md")
    assert second.skipped is True
    assert second.document_id == first.document_id
    assert second.chunk_count == first.chunk_count
    assert len(embedder.calls) == 1
    assert await repo.count_documents() == 1


async def test_ingest_force_replaces_chunks():
    service, repo, embedder = make_service()
    data = SAMPLE.encode()
    first = await service.ingest_bytes(data, "manual.md", chunk_size=40, chunk_overlap=5)
    second = await service.ingest_bytes(data, "manual.md", force=True, chunk_size=20, chunk_overlap=5)
    assert second.skipped is False
    assert second.chunk_count != first.chunk_count or second.chunk_count > 0
    assert len(embedder.calls) == 2
    assert await repo.count_documents() == 1


async def test_ingest_failure_marks_document_failed():
    service, repo, _ = make_service()
    with pytest.raises(BadRequestError):
        await service.ingest_bytes(b"data", "archive.zip")
    docs = await repo.list_documents()
    assert len(docs) == 1
    assert docs[0].status == DocumentStatus.FAILED
    assert "Unsupported" in (docs[0].error or "")


async def test_ingest_empty_file():
    service, repo, _ = make_service()
    with pytest.raises(BadRequestError):
        await service.ingest_bytes(b"", "empty.txt")
    assert await repo.count_documents() == 0


async def test_delete_document_removes_chunks_and_record():
    service, repo, _ = make_service()
    result = await service.ingest_bytes(SAMPLE.encode(), "manual.md")
    assert await service.delete_document(result.document_id) is True
    assert await repo.get(result.document_id) is None
    assert await repo.get_chunks(result.document_id) == []
    assert await service.delete_document(result.document_id) is False
