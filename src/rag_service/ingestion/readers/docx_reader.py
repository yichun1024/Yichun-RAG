"""DOCX reader backed by python-docx; preserves headings as headings list metadata."""

from io import BytesIO

from docx import Document

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import ParsedDocument
from rag_service.ingestion.readers.base import BaseReader


class DocxReader(BaseReader):
    extensions = (".docx",)
    file_type = "docx"

    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        try:
            document = Document(BytesIO(data))
        except Exception as exc:
            raise BadRequestError(f"Invalid DOCX file: {exc}") from exc

        lines: list[str] = []
        headings: list[dict[str, str]] = []
        paragraph_count = 0
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            paragraph_count += 1
            style_name = paragraph.style.name if paragraph.style is not None else ""
            if style_name.lower().startswith("heading") or style_name.lower().startswith("标题"):
                level = "".join(ch for ch in style_name if ch.isdigit()) or "1"
                headings.append({"level": level, "text": text})
                text = f"{'#' * int(level)} {text}"
            lines.append(text)

        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    lines.append(" | ".join(cells))

        metadata = {
            "file_name": file_name,
            "file_type": self.file_type,
            "paragraphs": paragraph_count,
            "headings": headings,
        }
        core = document.core_properties
        if core.title:
            metadata["title"] = core.title
        return [ParsedDocument(text="\n".join(lines), metadata=metadata)]
