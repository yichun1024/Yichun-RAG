"""HTML reader: strips boilerplate and extracts readable text."""

import re

from bs4 import BeautifulSoup

from rag_service.domain.models import ParsedDocument
from rag_service.ingestion.readers.base import BaseReader, decode_text


class HtmlReader(BaseReader):
    extensions = (".html", ".htm", ".xhtml")
    file_type = "html"

    def read(self, data: bytes, file_name: str) -> list[ParsedDocument]:
        text, encoding = decode_text(data)
        soup = BeautifulSoup(text, "lxml")
        for tag in soup(["script", "style", "noscript", "template", "svg", "iframe"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else None
        description = None
        meta = soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            description = str(meta["content"]).strip()
        raw_text = soup.get_text(separator="\n", strip=True)
        lines = [re.sub(r"[ \t\u3000]+", " ", line).strip() for line in raw_text.splitlines()]
        cleaned = "\n".join(line for line in lines if line)
        metadata = {"file_name": file_name, "file_type": self.file_type, "encoding": encoding}
        if title:
            metadata["title"] = title
        if description:
            metadata["description"] = description
        return [ParsedDocument(text=cleaned, metadata=metadata)]
