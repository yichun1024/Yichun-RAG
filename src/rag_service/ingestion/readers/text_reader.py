"""Plain text reader."""

from rag_service.domain.models import ParsedDocument
from rag_service.ingestion.readers.base import BaseReader, decode_text


class TextReader(BaseReader):
    extensions = (".txt", ".text", ".log")
    file_type = "text"

    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        text, encoding = decode_text(data)
        return [
            ParsedDocument(
                text=text, metadata={"file_name": file_name, "file_type": self.file_type, "encoding": encoding}
            )
        ]
