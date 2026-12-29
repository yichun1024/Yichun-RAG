"""Sentence-aware splitter that packs whole sentences up to a character budget."""

from __future__ import annotations

import re
from typing import Any

from rag_service.domain.models import ChunkDraft
from rag_service.ingestion.splitters.base import BaseSplitter


class SentenceSplitter(BaseSplitter):
    def __init__(self, max_chars: int = 200) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars

    def _units(self, text: str) -> list[str]:
        units: list[str] = []
        for sentence in re.split(r"(?<=[。！？!?；;])", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= self.max_chars:
                units.append(sentence)
            else:
                units.extend(sentence[i : i + self.max_chars] for i in range(0, len(sentence), self.max_chars))
        return units

    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        source = text.strip()
        if not source:
            return []
        base_metadata = dict(metadata or {})
        base_metadata.update({"max_chars": self.max_chars, "splitter": "sentence"})
        drafts: list[ChunkDraft] = []
        current = ""
        for unit in self._units(source):
            if current and len(current) + len(unit) > self.max_chars:
                drafts.append(ChunkDraft(index=len(drafts), text=current, metadata=dict(base_metadata)))
                current = ""
            current += unit
        if current:
            drafts.append(ChunkDraft(index=len(drafts), text=current, metadata=dict(base_metadata)))
        return drafts
