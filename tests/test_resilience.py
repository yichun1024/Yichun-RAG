
from rag_service.core.resilience import CircuitBreaker
from rag_service.domain.models import ScoredChunk
from rag_service.retrieval.hybrid import HybridRetriever
from rag_service.retrieval.rerank import RerankRetriever


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_circuit_breaker_state_transitions():
    clock = FakeClock()
    breaker = CircuitBreaker("demo", failure_threshold=2, recovery_timeout=10.0, clock=clock)
    assert breaker.allow_request() is True
    breaker.record_failure()
    assert breaker.state == "closed"
    assert breaker.allow_request() is True
    breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow_request() is False
    clock.now += 10.0
    assert breaker.allow_request() is True
    assert breaker.state == "half_open"
    breaker.record_success()
    assert breaker.state == "closed"
    assert breaker.failures == 0


def test_circuit_breaker_reopens_when_half_open_fails():
    clock = FakeClock()
    breaker = CircuitBreaker("demo", failure_threshold=1, recovery_timeout=5.0, clock=clock)
    breaker.record_failure()
    assert breaker.allow_request() is False
    clock.now += 5.0
    assert breaker.allow_request() is True
    breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.allow_request() is False


class FixedBase:
    def __init__(self):
        self.calls = 0

    async def retrieve(self, query, *, top_k=5, threshold=None, filters=None):
        self.calls += 1
        return [ScoredChunk(id=f"c{i}", document_id="d", chunk_index=i, text=f"text-{i}", score=0.5) for i in range(3)]


class CountingReranker:
    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    async def rerank(self, query, documents, top_n):
        self.calls += 1
        if self.error:
            raise self.error
        return [(0, 0.9)]


async def test_rerank_breaker_stops_calling_failing_reranker():
    base = FixedBase()
    reranker = CountingReranker(error=RuntimeError("rerank down"))
    breaker = CircuitBreaker("rerank", failure_threshold=2, recovery_timeout=60.0)
    retriever = RerankRetriever(base_retriever=base, reranker=reranker, top_k=2, candidate_k=3, breaker=breaker)
    for _ in range(4):
        results = await retriever.retrieve("query")
        assert len(results) == 2
    assert reranker.calls == 2
    assert base.calls == 4
    assert breaker.state == "open"


class FixedEmbedder:
    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FixedVector:
    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    async def search(self, embedding, *, top_k=5, threshold=0.0, filters=None):
        self.calls += 1
        if self.error:
            raise RuntimeError("vector down")
        return [ScoredChunk(id="v1", document_id="d", chunk_index=0, text="vector", score=0.9)]


class CountingKeyword:
    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    async def search(self, query, *, top_k=5, filters=None):
        self.calls += 1
        if self.error:
            raise RuntimeError("keyword down")
        return [ScoredChunk(id="k1", document_id="d", chunk_index=0, text="keyword", score=1.0)]


async def test_hybrid_keyword_breaker_skips_failing_store():
    keyword = CountingKeyword(error=RuntimeError("es down"))
    vector = FixedVector()
    breaker = CircuitBreaker("keyword", failure_threshold=2, recovery_timeout=60.0)
    retriever = HybridRetriever(
        embedder=FixedEmbedder(), vector_store=vector, keyword_store=keyword, keyword_breaker=breaker
    )
    for _ in range(4):
        results = await retriever.retrieve("query")
        assert [item.id for item in results] == ["v1"]
    assert keyword.calls == 2
    assert vector.calls == 4
    assert breaker.state == "open"


async def test_hybrid_recovers_after_breaker_window(monkeypatch):
    clock = FakeClock()
    keyword = CountingKeyword(error=RuntimeError("es down"))
    vector = FixedVector()
    breaker = CircuitBreaker("keyword", failure_threshold=1, recovery_timeout=10.0, clock=clock)
    retriever = HybridRetriever(
        embedder=FixedEmbedder(), vector_store=vector, keyword_store=keyword, keyword_breaker=breaker
    )
    await retriever.retrieve("query")
    assert keyword.calls == 1
    await retriever.retrieve("query")
    assert keyword.calls == 1
    clock.now += 10.0
    keyword.error = None
    await retriever.retrieve("query")
    assert keyword.calls == 2
    assert breaker.state == "closed"
