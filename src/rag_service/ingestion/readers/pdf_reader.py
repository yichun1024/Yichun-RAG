"""PDF reader backed by PyMuPDF; returns one parsed document per page."""

import pymupdf

from rag_service.core.exceptions import BadRequestError
from rag_service.domain.models import ParsedDocument
from rag_service.ingestion.readers.base import BaseReader


class PdfReader(BaseReader):
    extensions = (".pdf",)
    file_type = "pdf"

    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        try:
            document = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:  # pragma: no cover - depends on corrupt input
            raise BadRequestError(f"Invalid PDF file: {exc}") from exc
        try:
            if document.needs_pass:
                raise BadRequestError("Encrypted PDF files are not supported")
            title = (document.metadata or {}).get("title") or None
            total_pages = document.page_count
            pages: list[ParsedDocument] = []
            for page_index in range(total_pages):
                page = document.load_page(page_index)
                text = page.get_text("text").strip()
                if not text:
                    continue
                metadata = {
                    "file_name": file_name,
                    "file_type": self.file_type,
                    "page": page_index + 1,
                    "total_pages": total_pages,
                }
                if title:
                    metadata["title"] = title
                pages.append(ParsedDocument(text=text, metadata=metadata))
            if not pages:
                pages.append(
                    ParsedDocument(
                        text="",
                        metadata={
                            "file_name": file_name,
                            "file_type": self.file_type,
                            "total_pages": total_pages,
                            "scanned": True,
                        },
                    )
                )
            return pages
        finally:
            document.close()
