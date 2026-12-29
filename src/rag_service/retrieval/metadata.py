"""Unified metadata filter DSL shared by vector, keyword and answer pipelines."""

from __future__ import annotations

from typing import Any

from rag_service.core.exceptions import BadRequestError

MAX_FILTER_KEYS = 20
SCALAR_KEYS = {"document_id", "chunk_id", "file_name", "doc_type", "source"}


def normalize_filters(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate and normalize a metadata filter dict. Returns None when empty."""
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise BadRequestError("filters must be an object")
    if len(raw) > MAX_FILTER_KEYS:
        raise BadRequestError(f"Too many filter keys (max {MAX_FILTER_KEYS})")
    normalized: dict[str, Any] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise BadRequestError("Filter keys must be non-empty strings")
        key = key.strip()
        if value is None:
            continue
        if key == "tags":
            if isinstance(value, str):
                tags = [value]
            elif isinstance(value, list) and all(isinstance(tag, str) for tag in value):
                tags = [tag.strip() for tag in value if tag.strip()]
            else:
                raise BadRequestError("filters.tags must be a string or a list of strings")
            if not tags:
                raise BadRequestError("filters.tags must not be empty")
            normalized["tags"] = tags
        elif isinstance(value, (bool, int, float, str)):
            normalized[key] = str(value)
        else:
            raise BadRequestError(f"Filter '{key}' must be a scalar value")
    return normalized or None


def build_metadata_filters(
    *,
    file_name: str | None = None,
    doc_type: str | None = None,
    tags: list[str] | None = None,
    document_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    raw: dict[str, Any] = {
        "file_name": file_name,
        "doc_type": doc_type,
        "tags": tags,
        "document_id": document_id,
    }
    if extra:
        raw.update(extra)
    return normalize_filters(raw)
