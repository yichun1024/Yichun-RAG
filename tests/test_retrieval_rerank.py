from rag_service.domain.models import ScoredChunk
from rag_service.retrieval.rerank import RerankRetriever


def make_chunk(chunk_id: str, score: float = 0.5) -> ScoredChunk:
    return ScoredChunk(id=chunk_id, document_id="d", chunk_index=0, text=f"text-{chunk_id}", score=score)


class RecordingBaseRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls: list[dict] = []

    async def retrieve(self, query, *, top_k=5, threshold=None, filters=None):
        self.calls.append({"query": query, "top_k": top_k, "threshold": threshold, "filters": filters})
        return list(self.chunks)[:top_k]


class FakeReranker:
    def __init__(self, ranked=None, error=None):
        self.ranked = ranked or []
        self.error = error
        self.calls = []

    async def rerank(self, query, documents, top_n):
        self.calls.append({"query": query, "documents": list(documents), "top_n": top_n})
        if self.error:
            raise self.error
        return self.ranked


async def test_rerank_reorders_candidates_and_replaces_scores():
    base = RecordingBaseRetriever([make_chunk("a", 0.9), make_chunk("b", 0.8), make_chunk("c", 0.7)])
    reranker = FakeReranker([(2, 0.95), (0, 0.6)])
    retriever = RerankRetriever(base_retriever=base, reranker=reranker, top_k=2, candidate_k=3)
    results = await retriever.retrieve("query", threshold=0.1, filters={"file_name": "x"})
    assert [item.id for item in results] == ["c", "a"]
    assert results[0].score == 0.95
    assert results[0].source == "rerank"
    assert base.calls[0]["top_k"] == 3
    assert base.calls[0]["threshold"] == 0.1
    assert base.calls[0]["filters"] == {"file_name": "x"}
    assert reranker.calls[0]["top_n"] == 2
    assert reranker.calls[0]["documents"] == ["text-a", "text-b", "text-c"]


async def test_rerank_falls_back_when_upstream_fails():
    base = RecordingBaseRetriever([make_chunk("a"), make_chunk("b"), make_chunk("c")])
    retriever = RerankRetriever(
        base_retriever=base, reranker=FakeReranker(error=RuntimeError("rerank down")), top_k=2, candidate_k=3
    )
    results = await retriever.retrieve("q")
    assert [item.id for item in results] == ["a", "b"]
    assert all(item.source == "vector" for item in results)


async def test_rerank_disabled_or_short_circuit():
    base = RecordingBaseRetriever([make_chunk("a"), make_chunk("b")])
    reranker = FakeReranker([(1, 0.9)])
    disabled = RerankRetriever(base_retriever=base, reranker=reranker, top_k=1, enabled=False)
    results = await disabled.retrieve("q")
    assert [item.id for item in results] == ["a"]
    assert reranker.calls == []
    assert base.calls[0]["top_k"] == 1

    single = RerankRetriever(base_retriever=RecordingBaseRetriever([make_chunk("a")]), reranker=reranker, top_k=1)
    assert [item.id for item in await single.retrieve("q")] == ["a"]
    assert reranker.calls == []


async def test_rerank_backfills_when_reranker_returns_too_few():
    base = RecordingBaseRetriever([make_chunk("a"), make_chunk("b"), make_chunk("c")])
    retriever = RerankRetriever(base_retriever=base, reranker=FakeReranker([(1, 0.9)]), top_k=3, candidate_k=3)
    results = await retriever.retrieve("q")
    assert [item.id for item in results] == ["b", "a", "c"]
