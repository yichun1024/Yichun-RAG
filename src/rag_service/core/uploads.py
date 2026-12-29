"""Upload validation: size limits, extension allow-list and magic-byte checks."""

from __future__ import annotations

from pathlib import Path

from rag_service.core.exceptions import BadRequestError, PayloadTooLargeError
from rag_service.ingestion.readers import default_registry

IMAGE_MAGICS: dict[str, tuple[bytes, ...]] = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
}
TEXT_EXTENSIONS = {
    ".txt",
    ".text",
    ".log",
    ".md",
    ".markdown",
    ".mdx",
    ".json",
    ".jsonl",
    ".html",
    ".htm",
    ".xhtml",
    ".csv",
}


def validate_size(data: bytes, max_mb: int) -> None:
    if not data:
        raise BadRequestError("Empty file")
    limit = max_mb * 1024 * 1024
    if len(data) > limit:
        raise PayloadTooLargeError(f"File exceeds {max_mb} MB limit")


def validate_document_upload(data: bytes, file_name: str, *, max_mb: int) -> None:
    validate_size(data, max_mb)
    extension = Path(file_name).suffix.lower()
    supported = set(default_registry().supported_extensions)
    if extension not in supported:
        raise BadRequestError(
            f"Unsupported file format: {extension or '(none)'}",
            details={"supported": sorted(supported)},
        )
    if extension == ".pdf" and not data.lstrip().startswith(b"%PDF"):
        raise BadRequestError("File content does not match .pdf extension")
    if extension == ".docx" and not data.startswith(b"PK"):
        raise BadRequestError("File content does not match .docx extension")
    if extension in TEXT_EXTENSIONS and b"\x00" in data[:4096]:
        raise BadRequestError("Binary content is not allowed for text files")


def validate_generic_upload(data: bytes, file_name: str, *, max_mb: int) -> None:
    validate_size(data, max_mb)
    extension = Path(file_name).suffix.lower()
    magics = IMAGE_MAGICS.get(extension)
    if magics and not data.startswith(magics):
        raise BadRequestError(f"File content does not match {extension} extension")
