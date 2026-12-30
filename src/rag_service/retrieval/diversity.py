"""Lightweight MMR-style diversity reranking driven by lexical similarity.

Cross-encoder rerankers optimise relevance only; top-k results can end up being
near-duplicates from the same paragraph. This module greedily trades a little
relevance for novelty using Maximal Marginal Relevance:

    score(d) = (1 - diversity) * relevance(d) - diversity * max_similarity(d, selected)

No extra model calls are required, so it is cheap enough to run per request.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag_service.domain.models import ScoredChunk

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _tokens(text: str) -> set[str]:
    words = {word.lower() for word in _WORD_RE.findall(text)}
    cjk = _CJK_RE.findall(text)
    bigrams = {cjk[index] + cjk[index + 1] for index in range(len(cjk) - 1)}
    if len(cjk) == 1:
        bigrams.add(cjk[0])
    return words | bigrams


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def _normalized_scores(chunks: Sequence[ScoredChunk]) -> list[float]:
    scores = [float(chunk.score) for chunk in chunks]
    low, high = min(scores), max(scores)
    if high - low <= 1e-12:
        return [1.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def diversify(
    chunks: Sequence[ScoredChunk],
    *,
    top_k: int,
    diversity: float = 0.0,
) -> list[ScoredChunk]:
    """Select up to ``top_k`` chunks balancing relevance and novelty.

    ``diversity`` in ``[0, 1]``: 0 keeps pure relevance order, 1 prioritises
    novelty after picking the most relevant chunk first.
    """
    if top_k <= 0 or not chunks:
        return []
    if diversity <= 0:
        return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)[:top_k]
    pool = list(chunks)
    relevance = _normalized_scores(pool)
    token_sets = [_tokens(chunk.text) for chunk in pool]
    selected: list[int] = []
    remaining = list(range(len(pool)))
    while remaining and len(selected) < top_k:
        best_index = -1
        best_value = float("-inf")
        for index in remaining:
            redundancy = max(
                (_jaccard(token_sets[index], token_sets[chosen]) for chosen in selected),
                default=0.0,
            )
            value = (1.0 - diversity) * relevance[index] - diversity * redundancy
            if value > best_value or (value == best_value and relevance[index] > relevance[best_index]):
                best_value = value
                best_index = index
        selected.append(best_index)
        remaining.remove(best_index)
    return [pool[index] for index in selected]
