"""Markdown header-aware splitter preserving heading breadcrumbs in chunk metadata."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from rag_service.domain.models import ChunkDraft
from rag_service.ingestion.splitters.base import BaseSplitter

DEFAULT_MARKDOWN_HEADERS: tuple[tuple[str, str], ...] = (
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
)


class MarkdownHeaderTextSplitter(BaseSplitter):
    def __init__(
        self,
        headers_to_split_on: Sequence[tuple[str, str]] | None = None,
        *,
        strip_headers: bool = False,
        return_each_line: bool = False,
    ) -> None:
        self.headers_to_split_on = tuple(headers_to_split_on or DEFAULT_MARKDOWN_HEADERS)
        self._label_by_marker = dict(self.headers_to_split_on)
        self.strip_headers = strip_headers
        self.return_each_line = return_each_line

    def _split_sections(self, text: str) -> list[tuple[str, dict[str, str], str, str | None]]:
        sections: list[tuple[str, dict[str, str], str, str | None]] = []
        stack: list[tuple[int, str, str]] = []
        buffer: list[str] = []
        in_code_block = False

        def snapshot() -> tuple[dict[str, str], str, str | None]:
            headers_resolved = [label for _, label, _ in stack]
            headers = {label: title for _, label, title in stack}
            path = " > ".join(f"{label}: {title}" for _, label, title in stack)
            current = headers[headers_resolved[-1]] if headers_resolved else None
            return headers, path, current

        def flush() -> None:
            body = "\n".join(buffer).strip()
            buffer.clear()
            if body:
                headers, path, current = snapshot()
                sections.append((body, headers, path, current))

        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                buffer.append(raw_line)
                continue
            match = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", stripped) if not in_code_block else None
            if match and match.group(1) in self._label_by_marker:
                marker = match.group(1)
                title = match.group(2).strip()
                flush()
                level = len(marker)
                stack = [entry for entry in stack if entry[0] < level]
                stack.append((level, self._label_by_marker[marker], title))
                if not self.strip_headers:
                    buffer.append(stripped)
                continue
            buffer.append(raw_line)
        flush()
        return sections

    def split(self, text: str, metadata: dict[str, Any] | None = None) -> list[ChunkDraft]:
        source = text.strip()
        if not source:
            return []
        sections = self._split_sections(source)
        if not sections:
            sections = [(source, {}, "", None)]
        drafts: list[ChunkDraft] = []
        base = dict(metadata or {})
        for body, headers, heading_path, current in sections:
            pieces = [line.strip() for line in body.splitlines() if line.strip()] if self.return_each_line else [body]
            for piece in pieces:
                meta = {
                    **base,
                    "headers": headers,
                    "heading_path": heading_path,
                    "splitter": "markdown_header",
                }
                if current:
                    meta["heading"] = current
                drafts.append(ChunkDraft(index=len(drafts), text=piece, metadata=meta))
        return drafts
