"""PostgreSQL + pgvector repository implementing DocumentStore and VectorStore ports."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Select, delete, func, select
from sqlalchemy.exc import IntegrityError

from rag_service.domain.models import (
    Chunk,
    DocumentRecord,
    DocumentStatus,
    FeedbackRecord,
    FeedbackStats,
    ScoredChunk,
    utcnow,
)
from rag_service.infrastructure.db.models import ChunkRow, DocumentRow, FeedbackRow
from rag_service.infrastructure.db.session import Database


class PostgresRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def _to_document(row: DocumentRow) -> DocumentRecord:
        return DocumentRecord(
            id=row.id,
            source_type=row.source_type,
            file_name=row.file_name,
            content_hash=row.content_hash,
            source_uri=row.source_uri,
            status=DocumentStatus(row.status),
            error=row.error,
            metadata=dict(row.meta or {}),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @staticmethod
    def _to_chunk(row: ChunkRow) -> Chunk:
        return Chunk(
            id=row.id,
            document_id=row.document_id,
            chunk_index=row.chunk_index,
            text=row.content,
            content_hash=row.content_hash,
            token_count=row.token_count,
            parent_id=row.parent_id,
            metadata=dict(row.meta or {}),
        )

    # ------------------------------------------------------------------ documents
    async def create(self, record: DocumentRecord) -> DocumentRecord:
        row = DocumentRow(
            id=record.id,
            source_type=record.source_type,
            file_name=record.file_name,
            content_hash=record.content_hash,
            source_uri=record.source_uri,
            status=record.status.value,
            error=record.error,
            meta=record.metadata,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )
        try:
            async with self.database.session() as session:
                session.add(row)
                await session.commit()
        except IntegrityError as exc:
            raise ValueError(f"Document with content hash already exists: {record.content_hash}") from exc
        return self._to_document(row)

    async def get(self, document_id: str) -> DocumentRecord | None:
        async with self.database.session() as session:
            row = await session.get(DocumentRow, document_id)
            return self._to_document(row) if row else None

    async def get_by_hash(self, content_hash: str) -> DocumentRecord | None:
        async with self.database.session() as session:
            row = await session.scalar(select(DocumentRow).where(DocumentRow.content_hash == content_hash))
            return self._to_document(row) if row else None

    async def update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        *,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        async with self.database.session() as session:
            row = await session.get(DocumentRow, document_id)
            if row is None:
                return
            row.status = status.value
            row.error = error
            row.updated_at = utcnow()
            if metadata is not None:
                row.meta = {**(row.meta or {}), **metadata}
            await session.commit()

    async def list_documents(self, *, offset: int = 0, limit: int = 20) -> list[DocumentRecord]:
        async with self.database.session() as session:
            rows = await session.scalars(
                select(DocumentRow).order_by(DocumentRow.created_at.desc()).offset(offset).limit(limit)
            )
            return [self._to_document(row) for row in rows]

    async def count_documents(self) -> int:
        async with self.database.session() as session:
            return int(await session.scalar(select(func.count()).select_from(DocumentRow)) or 0)

    async def delete(self, document_id: str) -> bool:
        async with self.database.session() as session:
            row = await session.get(DocumentRow, document_id)
            if row is None:
                return False
            await session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            await session.delete(row)
            await session.commit()
            return True

    # ------------------------------------------------------------------ chunks / vectors
    async def add_chunks(
        self,
        document_id: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        async with self.database.session() as session:
            await session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            session.add_all(
                [
                    ChunkRow(
                        id=chunk.id,
                        document_id=document_id,
                        chunk_index=chunk.chunk_index,
                        content=chunk.text,
                        content_hash=chunk.content_hash,
                        token_count=chunk.token_count,
                        parent_id=chunk.parent_id,
                        meta=chunk.metadata,
                        embedding=embedding,
                    )
                    for chunk, embedding in zip(chunks, embeddings, strict=True)
                ]
            )
            await session.commit()

    async def get_chunks(self, document_id: str, *, limit: int = 100) -> list[Chunk]:
        async with self.database.session() as session:
            rows = await session.scalars(
                select(ChunkRow)
                .where(ChunkRow.document_id == document_id)
                .order_by(ChunkRow.chunk_index.asc())
                .limit(limit)
            )
            return [self._to_chunk(row) for row in rows]

    @staticmethod
    def _apply_filters(stmt: Select[Any], filters: dict[str, Any] | None) -> Select[Any]:
        if not filters:
            return stmt
        for key, value in filters.items():
            if value is None:
                continue
            if key in ("document_id", "source_type"):
                column = ChunkRow.document_id
                stmt = stmt.where(column == str(value))
            elif key == "chunk_id":
                stmt = stmt.where(ChunkRow.id == str(value))
            elif key == "tags":
                tags = value if isinstance(value, list) else [value]
                for tag in tags:
                    stmt = stmt.where(ChunkRow.meta.contains({"tags": [str(tag)]}))
            else:
                stmt = stmt.where(ChunkRow.meta[key].astext == str(value))
        return stmt

    async def search(
        self,
        embedding: list[float],
        *,
        top_k: int = 5,
        threshold: float = 0.0,
        filters: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        distance = ChunkRow.embedding.cosine_distance(list(embedding)).label("distance")
        stmt = select(ChunkRow, distance).where(ChunkRow.embedding.is_not(None))
        if threshold > 0:
            stmt = stmt.where(distance <= 1.0 - threshold)
        stmt = self._apply_filters(stmt, filters)
        stmt = stmt.order_by(distance.asc()).limit(top_k)
        async with self.database.session() as session:
            rows = (await session.execute(stmt)).all()
        return [
            ScoredChunk(
                id=row.ChunkRow.id,
                document_id=row.ChunkRow.document_id,
                chunk_index=row.ChunkRow.chunk_index,
                text=row.ChunkRow.content,
                score=float(1.0 - row.distance),
                metadata=dict(row.ChunkRow.meta or {}),
                source="vector",
            )
            for row in rows
        ]

    async def delete_document(self, document_id: str) -> int:
        async with self.database.session() as session:
            result = await session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            await session.commit()
            return int(getattr(result, "rowcount", 0) or 0)

    # ------------------------------------------------------------------ feedback
    async def add_feedback(self, record: FeedbackRecord) -> FeedbackRecord:
        row = FeedbackRow(
            id=record.id,
            question=record.question,
            answer=record.answer,
            rating=record.rating,
            mode=record.mode,
            comment=record.comment,
            sources=list(record.source_ids),
            created_at=record.created_at,
        )
        async with self.database.session() as session:
            session.add(row)
            await session.commit()
        return record

    async def feedback_stats(self) -> FeedbackStats:
        async with self.database.session() as session:
            rows = (await session.execute(select(FeedbackRow.rating, func.count()).group_by(FeedbackRow.rating))).all()
        counts = {str(rating): int(count) for rating, count in rows}
        up = counts.get("up", 0)
        down = counts.get("down", 0)
        total = up + down
        return FeedbackStats(total=total, up=up, down=down, up_rate=round(up / total, 4) if total else 0.0)

    async def delete_feedback(self, feedback_id: str) -> bool:
        async with self.database.session() as session:
            row = await session.get(FeedbackRow, feedback_id)
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
            return True
