import pytest

from rag_service.core.exceptions import UpstreamError
from rag_service.domain.models import ScoredChunk
from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.hybrid import HybridRetriever
from tests.fakes import FakeKeywordStore, HashEmbedder, InMemoryRepository

DOC_A = "差旅报销必须提供发票，出差结束后十五天内提交报销申请，住宿标准为每晚六百元。"
DOC_B = "年假制度：入职满一年可享受五天年假，年假申请需提前三天提交审批。"


class FixedVectorStore:
    def __init__(self, hits):
        self.hits = hits

    async def add_chunks(self, *args, **kwargs):
        return None

    async def search(self, embedding, *, top_k=5, threshold=0.0, filters=None):
        return list(self.hits)[:top_k]

    async def delete_document(self, document_id):
        return 0

    async def get_chunks(self, document_id, *, limit=100):
        return []


class FixedEmbedder:
    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FixedKeywordStore:
    def __init__(self, hits=None, error=None):
        self.hits = hits or []
        self.error = error

    async def ensure_index(self):
        return None

    async def index_chunks(self, chunks):
        return None

    async def search(self, query, *, top_k=5, filters=None):
        if self.error:
            raise self.error
        return list(self.hits)[:top_k]

    async def delete_document(self, document_id):
        return 0


class BrokenVectorStore(FixedVectorStore):
    async def search(self, *args, **kwargs):
        raise RuntimeError("pg down")


def hit(chunk_id: str, score: float = 1.0) -> ScoredChunk:
    return ScoredChunk(id=chunk_id, document_id="d", chunk_index=0, text=chunk_id, score=score)


async def test_rrf_fusion_scores_match_formula():
    vector = FixedVectorStore([hit("A"), hit("B")])
    keyword = FixedKeywordStore([hit("C"), hit("A")])
    retriever = HybridRetriever(
        embedder=FixedEmbedder(), vector_store=vector, keyword_store=keyword, top_k=3, candidate_k=10, rrf_k=60
    )
    results = await retriever.retrieve("query")
    assert [item.id for item in results] == ["A", "C", "B"]
    scores = {item.id: item.score for item in results}
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["C"] == pytest.approx(1 / 61)
    assert scores["B"] == pytest.approx(1 / 62)
    assert all(item.source == "hybrid" for item in results)


async def test_hybrid_retrieval_with_real_fakes_dedupes_chunks():
    repo = InMemoryRepository()
    keyword = FakeKeywordStore()
    embedder = HashEmbedder()
    service = IngestionService(
        repository=repo, embedder=embedder, keyword_store=keyword, chunk_size=40, chunk_overlap=5
    )
    await service.ingest_bytes(DOC_A.encode(), "expense.md")
    await service.ingest_bytes(DOC_B.encode(), "leave.md")
    retriever = HybridRetriever(
        embedder=embedder, vector_store=repo, keyword_store=keyword, top_k=4, threshold=0.0, candidate_k=10
    )
    results = await retriever.retrieve("差旅报销发票怎么提交")
    assert results
    assert len({item.id for item in results}) == len(results)
    assert results[0].metadata["file_name"] == "expense.md"
    assert "发票" in results[0].text
    assert all(item.source == "hybrid" for item in results)


async def test_hybrid_degrades_to_single_leg_when_one_store_fails():
    keyword_error = HybridRetriever(
        embedder=FixedEmbedder(),
        vector_store=FixedVectorStore([hit("v1"), hit("v2")]),
        keyword_store=FixedKeywordStore(error=RuntimeError("es down")),
        top_k=2,
    )
    assert [item.id for item in await keyword_error.retrieve("q")] == ["v1", "v2"]

    vector_error = HybridRetriever(
        embedder=FixedEmbedder(),
        vector_store=BrokenVectorStore([]),
        keyword_store=FixedKeywordStore([hit("k1")]),
        top_k=2,
    )
    assert [item.id for item in await vector_error.retrieve("q")] == ["k1"]


async def test_hybrid_raises_when_both_stores_fail():
    retriever = HybridRetriever(
        embedder=FixedEmbedder(),
        vector_store=BrokenVectorStore([]),
        keyword_store=FixedKeywordStore(error=RuntimeError("es down")),
    )
    with pytest.raises(UpstreamError):
        await retriever.retrieve("q")


async def test_hybrid_empty_query():
    retriever = HybridRetriever(
        embedder=FixedEmbedder(), vector_store=FixedVectorStore([]), keyword_store=FixedKeywordStore()
    )
    assert await retriever.retrieve("   ") == []
