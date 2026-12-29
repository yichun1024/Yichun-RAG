"""Integration tests for PostgresRepository; skipped automatically when PostgreSQL is unreachable."""

import uuid

import pytest

from rag_service.domain.models import (
    Chunk,
    DocumentRecord,
    DocumentStatus,
    make_chunk_id,
    sha256_hex,
)

pytestmark = pytest.mark.integration


def unit_vector(index: int, dim: int = 768) -> list[float]:
    vector = [0.0] * dim
    vector[index] = 1.0
    return vector


async def test_document_and_chunk_lifecycle(pg_repository):
    doc_id = uuid.uuid4().hex
    content_hash = sha256_hex(doc_id)
    record = DocumentRecord(
        id=doc_id,
        source_type="upload",
        file_name="report.md",
        content_hash=content_hash,
        metadata={"tenant": "t1"},
    )
    created = await pg_repository.create(record)
    try:
        assert created.id == doc_id
        fetched = await pg_repository.get(doc_id)
        assert fetched is not None and fetched.file_name == "report.md"
        by_hash = await pg_repository.get_by_hash(content_hash)
        assert by_hash is not None and by_hash.id == doc_id

        with pytest.raises(ValueError):
            await pg_repository.create(record)

        docs = await pg_repository.list_documents(limit=100)
        assert any(doc.id == doc_id for doc in docs)

        await pg_repository.update_status(doc_id, DocumentStatus.COMPLETED, metadata={"chunk_count": 2})
        completed = await pg_repository.get(doc_id)
        assert completed is not None
        assert completed.status == DocumentStatus.COMPLETED
        assert completed.metadata["tenant"] == "t1"
        assert completed.metadata["chunk_count"] == 2

        chunks = [
            Chunk(
                id=make_chunk_id(doc_id, index),
                document_id=doc_id,
                chunk_index=index,
                text=f"chunk number {index}",
                content_hash=sha256_hex(f"chunk number {index}"),
                token_count=4,
                metadata={"file_name": "report.md", "tags": ["finance"], "doc_type": "markdown"},
            )
            for index in range(2)
        ]
        await pg_repository.add_chunks(doc_id, chunks, [unit_vector(0), unit_vector(1)])
        stored = await pg_repository.get_chunks(doc_id)
        assert [chunk.chunk_index for chunk in stored] == [0, 1]

        hits = await pg_repository.search(unit_vector(0), top_k=5, threshold=0.9)
        assert len(hits) == 1
        assert hits[0].id == chunks[0].id
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)
        assert hits[0].source == "vector"

        both = await pg_repository.search(unit_vector(0), top_k=5, threshold=0.0)
        assert len(both) == 2
        assert both[0].chunk_index == 0

        filtered = await pg_repository.search(
            unit_vector(0), top_k=5, threshold=0.0, filters={"tags": "finance", "file_name": "report.md"}
        )
        assert len(filtered) == 2
        assert await pg_repository.search(unit_vector(0), top_k=5, threshold=0.0, filters={"tags": "other"}) == []

        await pg_repository.add_chunks(doc_id, chunks[:1], [unit_vector(1)])
        replaced = await pg_repository.get_chunks(doc_id)
        assert len(replaced) == 1

        assert await pg_repository.delete_document(doc_id) == 1
    finally:
        await pg_repository.delete(doc_id)
    assert await pg_repository.get(doc_id) is None
    assert await pg_repository.get_chunks(doc_id) == []
