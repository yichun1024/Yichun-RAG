"""Parent-child chunking: small children are indexed, large parent context is carried in metadata."""

from __future__ import annotations

from typing import Any

from rag_service.domain.models import ChunkDraft
from rag_service.ingestion.splitters.base import BaseSplitter
from rag_service.ingestion.splitters.overlap import OverlapParagraphSplitter


class ParentChildSplitter(BaseSplitter):
    def __init__(self, parent_size: int = 1200, child_size: int = 240, child_overlap: int = 40) -> None:
        if child_size > parent_size:
            raise ValueError("child_size must not exceed parent_size")
        self.parent_size = parent_size
        self.child_size = child_size
        self.child_overlap = child_overlap
        self._parent_splitter = OverlapParagraphSplitter(chunk_size=parent_size, overlap=0)
        self._child_splitter = OverlapParagraphSplitter(chunk_size=child_size, overlap=child_overlap)

    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        base = dict(metadata or {})
        parents = self._parent_splitter.split(text, base)
        drafts: list[ChunkDraft] = []
        for parent_index, parent in enumerate(parents):
            children = self._child_splitter.split(parent.text, base)
            for child in children:
                child.index = len(drafts)
                child.parent_index = parent_index
                child.metadata = {
                    **child.metadata,
                    "splitter": "parent_child",
                    "parent_index": parent_index,
                    "parent_text": parent.text,
                    "parent_char_count": len(parent.text),
                    "parent_count": len(parents),
                }
                drafts.append(child)
        return drafts
