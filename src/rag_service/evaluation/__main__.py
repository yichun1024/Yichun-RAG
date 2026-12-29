"""CLI: python -m rag_service.evaluation --dataset ... --output ... [--baseline ...]."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from rag_service.core.config import get_settings
from rag_service.core.container import build_container
from rag_service.evaluation.runner import EvaluationRunner, compare_reports, load_cases


async def run_evaluation(
    dataset_path: str,
    *,
    output_path: str | None = None,
    baseline_path: str | None = None,
    top_k: int = 5,
    threshold: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    settings = get_settings()
    container = build_container(settings)
    try:
        retriever = container.rerank_retriever or container.hybrid_retriever or container.rag_service
        if retriever is None:
            raise RuntimeError("No retriever configured: set DASHSCOPE_API_KEY")
        cases = load_cases(dataset_path)
        report = await EvaluationRunner(retriever).run(cases, top_k=top_k, threshold=threshold)
    finally:
        await container.close()

    comparison = None
    if baseline_path and Path(baseline_path).is_file():
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        comparison = compare_reports(baseline, report)
        report["baseline_comparison"] = comparison
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report, comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline retrieval evaluation")
    parser.add_argument("--dataset", default="examples/eval/golden.jsonl")
    parser.add_argument("--output", default="eval-report.json")
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args(argv)
    report, comparison = asyncio.run(
        run_evaluation(
            args.dataset,
            output_path=args.output,
            baseline_path=args.baseline,
            top_k=args.top_k,
            threshold=args.threshold,
        )
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if comparison is not None:
        print("baseline comparison:", json.dumps(comparison, ensure_ascii=False))
        if not comparison["passed"]:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
