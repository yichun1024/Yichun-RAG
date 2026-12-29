"""Word document heading splitter.

DocxReader renders heading styles as markdown-like lines (`#`, `##`, ...), so heading-aware splitting can
reuse the markdown header logic while keeping distinct metadata (`splitter=word_header`).
"""

from __future__ import annotations

from typing import Any

from rag_service.domain.models import ChunkDraft, ParsedDocument
from rag_service.ingestion.readers.docx_reader import DocxReader
from rag_service.ingestion.splitters.base import BaseSplitter
from rag_service.ingestion.splitters.markdown_header import MarkdownHeaderTextSplitter


class WordHeaderSplitter(BaseSplitter):
    def __init__(
        self,
        headers_to_split_on: tuple[tuple[str, str], ...] = (("#", "h1"), ("##", "h2"), ("###", "h3")),
        *,
        strip_headers: bool = False,
    ) -> None:
        self._delegate = MarkdownHeaderTextSplitter(headers_to_split_on, strip_headers=strip_headers)

    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        drafts = self._delegate.split(text, metadata)
        for draft in drafts:
            draft.metadata["splitter"] = "word_header"
        return drafts

    def split_docx(self, data: bytes, file_name: str = "document.docx") -> list[ChunkDraft]:
        documents: list[ParsedDocument] = DocxReader().read(data, file_name)
        drafts: list[ChunkDraft] = []
        for document in documents:
            for draft in self.split(document.text, document.metadata):
                draft.index = len(drafts)
                drafts.append(draft)
        return drafts
