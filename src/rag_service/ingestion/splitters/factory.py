"""Splitter factory used by ingestion pipelines and debug endpoints."""

from rag_service.core.exceptions import BadRequestError
from rag_service.ingestion.splitters.base import BaseSplitter
from rag_service.ingestion.splitters.markdown_header import MarkdownHeaderTextSplitter
from rag_service.ingestion.splitters.modal import ModalTextSplitter
from rag_service.ingestion.splitters.overlap import OverlapParagraphSplitter
from rag_service.ingestion.splitters.parent_child import ParentChildSplitter
from rag_service.ingestion.splitters.recursive import RecursiveCharacterTextSplitter
from rag_service.ingestion.splitters.sentence import SentenceSplitter
from rag_service.ingestion.splitters.word_heading import WordHeaderSplitter


def build_splitter(name: str, chunk_size: int = 500, overlap: int = 50) -> BaseSplitter:
    try:
        return _build(name, chunk_size, overlap)
    except ValueError as exc:
        raise BadRequestError(str(exc)) from exc


def _build(name: str, chunk_size: int, overlap: int) -> BaseSplitter:
    strategy = name.strip().lower()
    if strategy == "overlap":
        return OverlapParagraphSplitter(chunk_size=chunk_size, overlap=overlap)
    if strategy == "recursive":
        return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    if strategy == "sentence":
        return SentenceSplitter(max_chars=chunk_size)
    if strategy == "markdown":
        return MarkdownHeaderTextSplitter()
    if strategy == "parent_child":
        return ParentChildSplitter(parent_size=chunk_size * 3, child_size=chunk_size, child_overlap=overlap)
    if strategy == "word_header":
        return WordHeaderSplitter()
    if strategy == "modal":
        return ModalTextSplitter(chunk_size=chunk_size, overlap=overlap)
    raise BadRequestError(
        f"Unknown splitter strategy: {name}",
        details={"supported": ["overlap", "recursive", "sentence", "markdown", "parent_child", "word_header", "modal"]},
    )
