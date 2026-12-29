"""Document ingestion pipeline: parse -> clean -> split -> embed -> store."""

from __future__ import annotations

import re
import uuid
from typing import Any, Protocol

from rag_service.core.exceptions import BadRequestError
from rag_service.core.logging import get_logger
from rag_service.domain.models import (
    Chunk,
    DocumentRecord,
    DocumentStatus,
    IngestResult,
    make_chunk_id,
    sha256_hex,
)
from rag_service.domain.ports import Embedder, KeywordStore
from rag_service.ingestion.cleaner import DocumentCleaner
from rag_service.ingestion.multimodal import PdfMultimodalProcessor
from rag_service.ingestion.readers import ReaderRegistry, default_registry
from rag_service.ingestion.splitters import build_splitter

logger = get_logger("rag_service.ingest")

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def estimate_tokens(text: str) -> int:
    cjk = len(_CJK_RE.findall(text))
    words = len(_WORD_RE.findall(text))
    return max(1, cjk + words)


class IngestionRepository(Protocol):
    async def create(self, record: DocumentRecord) -> DocumentRecord: ...
    async def get(self, document_id: str) -> DocumentRecord | None: ...
    async def get_by_hash(self, content_hash: str) -> DocumentRecord | None: ...
    async def update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None: ...
    async def add_chunks(self, document_id: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    async def get_chunks(self, document_id: str, *, limit: int = 100) -> list[Chunk]: ...
    async def delete_document(self, document_id: str) -> int: ...
    async def delete(self, document_id: str) -> bool: ...


class IngestionService:
    def __init__(
        self,
        *,
        repository: IngestionRepository,
        embedder: Embedder,
        reader_registry: ReaderRegistry | None = None,
        keyword_store: KeywordStore | None = None,
        splitter: str = "overlap",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        multimodal_processor: PdfMultimodalProcessor | None = None,
        cache: Any | None = None,
    ) -> None:
        self.repository = repository
        self.embedder = embedder
        self.reader_registry = reader_registry or default_registry()
        self.keyword_store = keyword_store
        self.splitter = splitter
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._keyword_ready = False
        self.multimodal_processor = multimodal_processor
        self.cache = cache

    async def ingest_bytes(
        self,
        data: bytes,
        file_name: str,
        *,
        source_type: str = "upload",
        source_uri: str = "",
        metadata: dict[str, Any] | None = None,
        splitter: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        force: bool = False,
    ) -> IngestResult:
        if not data:
            raise BadRequestError("Empty file")
        content_hash = sha256_hex(data)
        existing = await self.repository.get_by_hash(content_hash)
        if existing is not None and existing.status == DocumentStatus.COMPLETED and not force:
            return IngestResult(
                document_id=existing.id,
                file_name=existing.file_name,
                status=existing.status,
                chunk_count=int(existing.metadata.get("chunk_count", 0)),
                skipped=True,
            )

        if existing is not None:
            document_id = existing.id
            await self.repository.update_status(document_id, DocumentStatus.PROCESSING, error=None)
        else:
            document_id = uuid.uuid4().hex
            record = DocumentRecord(
                id=document_id,
                source_type=source_type,
                file_name=file_name,
                content_hash=content_hash,
                source_uri=source_uri,
                status=DocumentStatus.PROCESSING,
                metadata=dict(metadata or {}),
            )
            await self.repository.create(record)

        try:
            if self.multimodal_processor is not None and file_name.lower().endswith(".pdf"):
                parsed = await self.multimodal_processor.process_pdf(data, file_name)
            else:
                parsed = self.reader_registry.read(data, file_name)
            cleaned = DocumentCleaner.clean_documents(parsed)
            if not cleaned or all(not document.text.strip() for document in cleaned):
                raise BadRequestError("No extractable text found in file")

            splitter_name = splitter or self.splitter
            size = chunk_size or self.chunk_size
            overlap = self.chunk_overlap if chunk_overlap is None else chunk_overlap
            chunker = build_splitter(splitter_name, chunk_size=size, overlap=overlap)

            chunks: list[Chunk] = []
            for document in cleaned:
                doc_type = str(document.metadata.get("file_type", "unknown"))
                for draft in chunker.split(document.text, document.metadata):
                    draft_metadata = {
                        **document.metadata,
                        **draft.metadata,
                        "file_name": file_name,
                        "doc_type": doc_type,
                        "chunk_index": len(chunks),
                    }
                    chunks.append(
                        Chunk(
                            id=make_chunk_id(document_id, len(chunks)),
                            document_id=document_id,
                            chunk_index=len(chunks),
                            text=draft.text,
                            content_hash=sha256_hex(draft.text),
                            token_count=estimate_tokens(draft.text),
                            parent_id=None,
                            metadata=draft_metadata,
                        )
                    )
            if not chunks:
                raise BadRequestError("Document produced no chunks")

            embeddings = await self.embedder.embed([chunk.text for chunk in chunks])
            if len(embeddings) != len(chunks):
                raise BadRequestError("Embedding count mismatch")
            await self.repository.add_chunks(document_id, chunks, embeddings)

            keyword_indexed = bool(self.keyword_store)
            if self.keyword_store is not None:
                keyword_indexed = await self._index_keyword(document_id, chunks)

            await self.repository.update_status(
                document_id,
                DocumentStatus.COMPLETED,
                error=None,
                metadata={
                    "chunk_count": len(chunks),
                    "splitter": splitter_name,
                    "chunk_size": size,
                    "chunk_overlap": overlap,
                    "keyword_indexed": keyword_indexed,
                    **(metadata or {}),
                },
            )
            logger.info("document_ingested", document_id=document_id, file_name=file_name, chunks=len(chunks))
            await self._bump_corpus_version()
            return IngestResult(
                document_id=document_id,
                file_name=file_name,
                status=DocumentStatus.COMPLETED,
                chunk_count=len(chunks),
            )
        except Exception as exc:
            await self.repository.update_status(document_id, DocumentStatus.FAILED, error=str(exc)[:500])
            logger.warning("document_ingest_failed", document_id=document_id, error=str(exc))
            raise

    async def _index_keyword(self, document_id: str, chunks: list[Chunk]) -> bool:
        if self.keyword_store is None:
            return False
        for attempt in range(2):
            try:
                if not self._keyword_ready:
                    await self.keyword_store.ensure_index()
                    self._keyword_ready = True
                await self.keyword_store.index_chunks(chunks)
                return True
            except Exception:
                logger.exception("keyword_index_failed", document_id=document_id, attempt=attempt + 1)
        return False

    async def _bump_corpus_version(self) -> None:
        if self.cache is None:
            return
        try:
            await self.cache.bump_version("corpus")
        except Exception:
            logger.warning("cache_version_bump_failed", exc_info=True)

    async def delete_document(self, document_id: str) -> bool:
        record = await self.repository.get(document_id)
        if record is None:
            return False
        await self.repository.delete_document(document_id)
        if self.keyword_store is not None:
            try:
                await self.keyword_store.delete_document(document_id)
            except Exception:
                logger.exception("keyword_delete_failed", document_id=document_id)
        deleted = await self.repository.delete(document_id)
        if deleted:
            await self._bump_corpus_version()
        return deleted
