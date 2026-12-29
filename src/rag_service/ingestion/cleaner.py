"""CJK-aware document cleaning.

Unlike the original Java implementation, paragraph boundaries are preserved while whitespace inside a
line is normalized, so paragraph de-duplication actually works.
"""

import re
import unicodedata

from rag_service.domain.models import ParsedDocument

_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_INLINE_SPACE = re.compile(r"[ \t\u3000\xa0]+")


class DocumentCleaner:
    @staticmethod
    def clean_text(text: str) -> str:
        if not text:
            return ""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = _ZERO_WIDTH.sub("", normalized)
        chars: list[str] = []
        for ch in normalized:
            if ch in ("\n", "\t"):
                chars.append(ch)
                continue
            if unicodedata.category(ch) == "Cc":
                continue
            chars.append(ch)
        normalized = "".join(chars)

        paragraphs: list[str] = []
        seen: set[str] = set()
        for raw_line in normalized.split("\n"):
            line = _INLINE_SPACE.sub(" ", raw_line).strip()
            if not line or line in seen:
                continue
            seen.add(line)
            paragraphs.append(line)
        return "\n".join(paragraphs)

    @classmethod
    def clean_document(cls, document: ParsedDocument) -> ParsedDocument | None:
        cleaned = cls.clean_text(document.text)
        if not cleaned:
            return None
        return ParsedDocument(text=cleaned, metadata=dict(document.metadata))

    @classmethod
    def clean_documents(cls, documents: list[ParsedDocument]) -> list[ParsedDocument]:
        cleaned_documents: list[ParsedDocument] = []
        for document in documents:
            cleaned = cls.clean_document(document)
            if cleaned is not None:
                cleaned_documents.append(cleaned)
        return cleaned_documents
