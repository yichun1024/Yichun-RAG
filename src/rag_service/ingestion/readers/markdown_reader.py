"""Markdown reader."""

import re

from rag_service.domain.models import ParsedDocument
from rag_service.ingestion.readers.base import BaseReader, decode_text


class MarkdownReader(BaseReader):
    extensions = (".md", ".markdown", ".mdx")
    file_type = "markdown"

    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        text, encoding = decode_text(data)
        title = None
        for line in text.splitlines():
            match = re.match(r"^#\s+(.+?)\s*$", line)
            if match:
                title = match.group(1).strip()
                break
        metadata = {"file_name": file_name, "file_type": self.file_type, "encoding": encoding}
        if title:
            metadata["title"] = title
        return [ParsedDocument(text=text, metadata=metadata)]
