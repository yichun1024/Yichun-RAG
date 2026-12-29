"""Multimodal splitter that keeps `<image ...>` tags atomic while chunking surrounding text."""

from __future__ import annotations

import re
from typing import Any

from rag_service.domain.models import ChunkDraft
from rag_service.ingestion.splitters.base import BaseSplitter
from rag_service.ingestion.splitters.recursive import RecursiveCharacterTextSplitter

IMAGE_TAG_RE = re.compile(r"<image\b[^>]*?(?:/>|>.*?</image>)", re.DOTALL)
IMAGE_TAG_SPLIT_RE = re.compile(r"(<image\b[^>]*?(?:/>|>.*?</image>))", re.DOTALL)
IMAGE_SRC_RE = re.compile(r"""src=["']([^"']+)["']""")


class ModalTextSplitter(BaseSplitter):
    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=0)

    def _atoms(self, text: str) -> list[tuple[str, str]]:
        atoms: list[tuple[str, str]] = []
        for part in IMAGE_TAG_SPLIT_RE.split(text):
            if not part:
                continue
            if IMAGE_TAG_RE.fullmatch(part):
                atoms.append(("image", part))
                continue
            for draft in self._text_splitter.split(part):
                atoms.append(("text", draft.text))
        return atoms

    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        source = text.strip()
        if not source:
            return []
        base_metadata = dict(metadata or {})
        base_metadata.update({"chunk_size": self.chunk_size, "overlap": self.overlap, "splitter": "modal"})

        atoms = self._atoms(source)
        if not atoms:
            return []
        drafts: list[ChunkDraft] = []
        current: list[tuple[str, str]] = []

        def render(items: list[tuple[str, str]]) -> str:
            return "".join(value for _, value in items).strip()

        def flush() -> None:
            content = render(current)
            if not content:
                return
            images = IMAGE_SRC_RE.findall(content)
            meta = {**base_metadata, "images": images}
            drafts.append(
                ChunkDraft(
                    index=len(drafts),
                    text=content,
                    metadata=meta,
                    parent_index=len(drafts) if images else None,
                )
            )

        for kind, value in atoms:
            if not current:
                current = [(kind, value)]
                continue
            if len(render(current)) + len(value) <= self.chunk_size:
                current.append((kind, value))
                continue
            previous = current
            flush()
            tail: list[tuple[str, str]] = []
            tail_len = 0
            for prev_kind, prev_value in reversed(previous):
                if prev_kind != "text" or tail_len + len(prev_value) > self.overlap:
                    break
                tail.insert(0, (prev_kind, prev_value))
                tail_len += len(prev_value)
            if len(render(tail)) + len(value) <= self.chunk_size or (kind == "image" and tail_len == 0):
                current = tail + [(kind, value)]
            else:
                current = [(kind, value)]
        flush()
        return drafts
