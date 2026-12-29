"""Splitter base contract."""

from abc import ABC, abstractmethod
from typing import Any

from rag_service.domain.models import ChunkDraft


class BaseSplitter(ABC):
    @abstractmethod
    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        """Split text into ordered chunk drafts; must be deterministic."""

    def split_drafts(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        drafts = self.split(text, metadata)
        for index, draft in enumerate(drafts):
            draft.index = index
        return drafts
