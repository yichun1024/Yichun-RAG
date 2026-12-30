"""Domain models shared across adapters and services."""

import hashlib
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

CHUNK_NAMESPACE = uuid.UUID("6f1a2a7e-3b1d-4a0e-9e1f-2c7b5d4a9e10")


def utcnow() -> datetime:
    return datetime.now(UTC)


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def make_chunk_id(document_id: str, index: int) -> str:
    return uuid.uuid5(CHUNK_NAMESPACE, f"{document_id}:{index}").hex


class DocumentStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ParsedDocument(BaseModel):
    """Output of a reader: normalized text plus source metadata."""

    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkDraft(BaseModel):
    """A chunk produced by a splitter, before persistence."""

    index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    parent_index: int | None = None


class Chunk(BaseModel):
    id: str
    document_id: str
    chunk_index: int
    text: str
    content_hash: str
    token_count: int = 0
    parent_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(BaseModel):
    id: str
    document_id: str = ""
    chunk_index: int = 0
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    source: str = "vector"


class DocumentRecord(BaseModel):
    id: str
    source_type: str
    file_name: str
    content_hash: str
    source_uri: str = ""
    status: DocumentStatus = DocumentStatus.PENDING
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatResult(BaseModel):
    content: str
    usage: dict[str, Any] = Field(default_factory=dict)
    model: str | None = None


class IngestResult(BaseModel):
    document_id: str
    file_name: str
    status: DocumentStatus
    chunk_count: int = 0
    skipped: bool = False
    error: str | None = None


class SourceRef(BaseModel):
    index: int
    chunk_id: str
    document_id: str = ""
    file_name: str = ""
    score: float = 0.0
    snippet: str = ""


class CitationReport(BaseModel):
    used: list[int] = Field(default_factory=list)
    invalid: list[int] = Field(default_factory=list)
    removed: int = 0
    source_count: int = 0


class AnswerResult(BaseModel):
    answer: str
    sources: list[SourceRef] = Field(default_factory=list)
    mode: str = "naive"
    usage: dict[str, Any] = Field(default_factory=dict)
    route: str | None = None
    citation_report: CitationReport | None = None


class SqlResult(BaseModel):
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)


class FeedbackRecord(BaseModel):
    id: str
    question: str
    answer: str
    rating: Literal["up", "down"]
    mode: str = "naive"
    comment: str = ""
    source_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class FeedbackStats(BaseModel):
    total: int = 0
    up: int = 0
    down: int = 0
    up_rate: float = 0.0


class JobRecord(BaseModel):
    id: str
    job_type: str
    status: JobStatus = JobStatus.QUEUED
    stage: str = "queued"
    progress: float = 0.0
    document_id: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
