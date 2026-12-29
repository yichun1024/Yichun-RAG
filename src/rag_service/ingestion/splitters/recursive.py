"""Recursive character splitter with configurable separator hierarchy."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from rag_service.domain.models import ChunkDraft
from rag_service.ingestion.splitters.base import BaseSplitter

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? ", " ", "")


class RecursiveCharacterTextSplitter(BaseSplitter):
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: Sequence[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators) if separators is not None else DEFAULT_SEPARATORS

    def _split_atoms(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        separator = separators[0]
        if separator == "":
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        pieces = [piece for piece in re.split(f"({re.escape(separator)})", text) if piece]
        units: list[str] = []
        index = 0
        while index < len(pieces):
            piece = pieces[index]
            if index + 1 < len(pieces) and pieces[index + 1] == separator:
                units.append(piece + separator)
                index += 2
            else:
                units.append(piece)
                index += 1
        atoms: list[str] = []
        for unit in units:
            if len(unit) <= self.chunk_size:
                atoms.append(unit)
            else:
                atoms.extend(self._split_atoms(unit, separators[1:]))
        return atoms

    def _merge(self, atoms: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""
        for atom in atoms:
            if not current:
                current = atom
            elif len(current) + len(atom) <= self.chunk_size:
                current += atom
            else:
                chunks.append(current)
                tail = current[-self.chunk_overlap :] if self.chunk_overlap else ""
                allowed = max(0, self.chunk_size - len(atom))
                if len(tail) > allowed:
                    tail = tail[-allowed:] if allowed else ""
                current = tail + atom
        if current:
            chunks.append(current)
        return [chunk.strip() for chunk in chunks if chunk.strip()]

    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        source = text.strip()
        if not source:
            return []
        atoms = [atom for atom in self._split_atoms(source, list(self.separators)) if atom]
        base_metadata = dict(metadata or {})
        base_metadata.update({"chunk_size": self.chunk_size, "overlap": self.chunk_overlap, "splitter": "recursive"})
        return [
            ChunkDraft(index=index, text=chunk, metadata=dict(base_metadata))
            for index, chunk in enumerate(self._merge(atoms))
        ]
