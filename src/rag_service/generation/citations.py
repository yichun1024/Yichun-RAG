"""Citation validation for generated answers."""

from __future__ import annotations

import re

from rag_service.domain.models import CitationReport

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")


def validate_citations(answer: str, source_count: int) -> tuple[str, CitationReport]:
    """Drop citation markers that do not map to a provided source.

    Markers within ``1..source_count`` are kept as-is. Out-of-range markers
    (``[0]``, ``[7]`` when only two sources exist) are removed so the final
    answer never points at a non-existent reference.
    """
    used: set[int] = set()
    invalid: set[int] = set()
    removed = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal removed
        number = int(match.group(1))
        if 1 <= number <= source_count:
            used.add(number)
            return match.group(0)
        invalid.add(number)
        removed += 1
        return ""

    cleaned = _CITATION_RE.sub(replace, answer or "")
    if removed:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t]+([，。；：、,.!?！？])", r"\1", cleaned).strip()
    report = CitationReport(
        used=sorted(used),
        invalid=sorted(invalid),
        removed=removed,
        source_count=source_count,
    )
    return cleaned, report
