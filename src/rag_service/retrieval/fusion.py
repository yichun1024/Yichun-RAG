"""Result fusion helpers shared by multi-query and hybrid retrieval."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from rag_service.domain.models import ScoredChunk


def dedupe_merge(result_lists: Sequence[Sequence[ScoredChunk]], top_k: int) -> list[ScoredChunk]:
    """Merge ranked result lists by chunk id, keeping the highest score for each chunk."""
    best: dict[str, ScoredChunk] = {}
    for results in result_lists:
        for chunk in results:
            existing = best.get(chunk.id)
            if existing is None or chunk.score > existing.score:
                best[chunk.id] = chunk
    ordered = sorted(best.values(), key=lambda item: (-item.score, item.id))
    return ordered[: max(0, top_k)]


def rrf_fuse(
    ranked_lists: Sequence[Iterable[str]],
    chunk_lookup: dict[str, ScoredChunk],
    *,
    top_k: int = 5,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[ScoredChunk]:
    """Reciprocal Rank Fusion over lists of chunk ids (1-based ranks)."""
    scores: dict[str, float] = {}
    for list_index, ranked in enumerate(ranked_lists):
        weight = weights[list_index] if weights and list_index < len(weights) else 1.0
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[: max(0, top_k)]
    results: list[ScoredChunk] = []
    for chunk_id, score in ordered:
        chunk = chunk_lookup.get(chunk_id)
        if chunk is not None:
            results.append(chunk.model_copy(update={"score": score}))
    return results
