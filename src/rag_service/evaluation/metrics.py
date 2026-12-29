"""Retrieval metrics: HitRate@k, Recall@k and MRR."""

from __future__ import annotations


def case_metrics(relevance: list[bool], total_relevant: int, k: int) -> dict[str, float]:
    """Compute hit rate, recall and MRR from per-rank relevance flags (top-k considered)."""
    top = relevance[:k]
    hits = sum(1 for flag in top if flag)
    hit_rate = 1.0 if hits > 0 else 0.0
    recall = min(1.0, hits / total_relevant) if total_relevant > 0 else 0.0
    mrr = 0.0
    for rank, flag in enumerate(top, start=1):
        if flag:
            mrr = 1.0 / rank
            break
    return {"hit_rate": hit_rate, "recall": recall, "mrr": mrr}


def aggregate(per_case: list[dict[str, float]]) -> dict[str, float]:
    if not per_case:
        return {"hit_rate": 0.0, "recall": 0.0, "mrr": 0.0}
    count = len(per_case)
    return {key: sum(case[key] for case in per_case) / count for key in ("hit_rate", "recall", "mrr")}
