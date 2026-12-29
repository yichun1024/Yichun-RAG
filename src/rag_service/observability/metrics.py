"""Prometheus metrics registry and helpers."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.http_requests = Counter(
            "rag_http_requests_total",
            "HTTP requests processed",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.http_duration = Histogram(
            "rag_request_duration_seconds",
            "HTTP request duration in seconds",
            ["method", "path"],
            registry=self.registry,
        )
        self.retrieval_results = Histogram(
            "rag_retrieval_results",
            "Number of results returned per retrieval call",
            ["mode"],
            buckets=(0, 1, 3, 5, 10, 20, 50, 100),
            registry=self.registry,
        )
        self.retrieval_calls = Counter(
            "rag_retrieval_calls_total",
            "Retrieval calls",
            ["mode"],
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            "rag_llm_tokens_total",
            "LLM tokens reported by usage",
            ["mode"],
            registry=self.registry,
        )

    def record_http(self, method: str, path: str, status: int, duration_seconds: float) -> None:
        self.http_requests.labels(method=method, path=path, status=str(status)).inc()
        self.http_duration.labels(method=method, path=path).observe(duration_seconds)

    def record_retrieval(self, mode: str, count: int) -> None:
        self.retrieval_calls.labels(mode=mode).inc()
        self.retrieval_results.labels(mode=mode).observe(count)

    def record_llm_usage(self, mode: str, usage: dict | None) -> None:
        if not usage:
            return
        tokens = usage.get("total_tokens") or 0
        try:
            total = int(tokens)
        except (TypeError, ValueError):
            return
        if total > 0:
            self.llm_tokens.labels(mode=mode).inc(total)

    def render(self) -> bytes:
        return generate_latest(self.registry)


PROMETHEUS_CONTENT_TYPE = CONTENT_TYPE_LATEST
