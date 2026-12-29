"""Fixed-size overlapping splitter that prefers to cut at sentence/paragraph boundaries."""

from typing import Any

from rag_service.domain.models import ChunkDraft
from rag_service.ingestion.splitters.base import BaseSplitter

_BREAK_CHARS = set("。！？!?；;.\n")


class OverlapParagraphSplitter(BaseSplitter):
    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        source = text.strip()
        if not source:
            return []
        base_metadata = dict(metadata or {})
        base_metadata.update({"chunk_size": self.chunk_size, "overlap": self.overlap})
        if len(source) <= self.chunk_size:
            return [ChunkDraft(index=0, text=source, metadata=base_metadata)]

        drafts: list[ChunkDraft] = []
        length = len(source)
        start = 0
        index = 0
        min_cut = max(1, self.chunk_size // 3)
        while start < length:
            end = min(start + self.chunk_size, length)
            if end < length:
                for pos in range(end - 1, start + min_cut - 1, -1):
                    if source[pos] in _BREAK_CHARS:
                        end = pos + 1
                        break
            chunk = source[start:end].strip()
            if chunk:
                drafts.append(ChunkDraft(index=index, text=chunk, metadata=dict(base_metadata)))
                index += 1
            if end >= length:
                break
            next_start = max(end - self.overlap, start + 1)
            while next_start < end and source[next_start] in " \t\n":
                next_start += 1
            start = next_start
        return drafts
