"""Reader registry: maps file extensions to reader implementations."""

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import ParsedDocument
from rag_service.ingestion.readers.base import BaseReader


class ReaderRegistry:
    def __init__(self) -> None:
        self._readers: dict[str, BaseReader] = {}

    def register(self, reader: BaseReader) -> None:
        for extension in reader.extensions:
            self._readers[extension.lower()] = reader

    @property
    def supported_extensions(self) -> list[str]:
        return sorted(self._readers)

    def get(self, file_name: str) -> BaseReader:
        suffix = "." + file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""
        reader = self._readers.get(suffix)
        if reader is None:
            raise BadRequestError(
                f"Unsupported file format: {suffix or '(none)'}",
                details={"supported": self.supported_extensions},
            )
        return reader

    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        if not data:
            raise BadRequestError("Empty file")
        return self.get(file_name).read(data, file_name)


def default_registry() -> ReaderRegistry:
    from rag_service.ingestion.readers.docx_reader import DocxReader
    from rag_service.ingestion.readers.html_reader import HtmlReader
    from rag_service.ingestion.readers.json_reader import JsonReader
    from rag_service.ingestion.readers.markdown_reader import MarkdownReader
    from rag_service.ingestion.readers.pdf_reader import PdfReader
    from rag_service.ingestion.readers.text_reader import TextReader

    registry = ReaderRegistry()
    for reader in (TextReader(), MarkdownReader(), JsonReader(), HtmlReader(), PdfReader(), DocxReader()):
        registry.register(reader)
    return registry
