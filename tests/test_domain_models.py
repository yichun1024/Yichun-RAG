from rag_service.domain.models import (
    Chunk,
    ChunkDraft,
    DocumentRecord,
    DocumentStatus,
    make_chunk_id,
    sha256_hex,
)


def test_chunk_id_is_stable_and_unique():
    first = make_chunk_id("doc-1", 0)
    assert first == make_chunk_id("doc-1", 0)
    assert first != make_chunk_id("doc-1", 1)
    assert first != make_chunk_id("doc-2", 0)
    assert len(first) == 32


def test_sha256_hex_accepts_str_and_bytes():
    assert sha256_hex("abc") == sha256_hex(b"abc")
    assert len(sha256_hex("abc")) == 64


def test_document_defaults():
    record = DocumentRecord(id="d1", source_type="upload", file_name="a.md", content_hash="h")
    assert record.status == DocumentStatus.PENDING
    assert record.created_at.tzinfo is not None
    assert record.metadata == {}


def test_chunk_and_draft_serialization():
    chunk = Chunk(id="c1", document_id="d1", chunk_index=0, text="hello", content_hash="h", metadata={"page": 1})
    assert chunk.model_dump()["metadata"] == {"page": 1}
    draft = ChunkDraft(index=0, text="hello")
    assert draft.parent_index is None
