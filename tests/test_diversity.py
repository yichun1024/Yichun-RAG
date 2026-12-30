"""Diversity reranking tests (MMR-lite) and retrieval API wiring."""

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.domain.models import ScoredChunk
from rag_service.main import create_app
from rag_service.retrieval.diversity import diversify
from tests.helpers import fake_container

DUP = "差旅报销必须提供发票，报销申请需在十五天内提交。"
NOVEL = "年假制度规定入职满一年享受五天年假，需提前三天申请。"


def chunk(index: int, text: str, score: float) -> ScoredChunk:
    return ScoredChunk(
        id=f"c{index}",
        document_id="d1",
        chunk_index=index,
        text=text,
        score=score,
        metadata={"file_name": "handbook.md"},
    )


def test_diversity_zero_keeps_pure_relevance_order():
    chunks = [chunk(0, "甲", 0.5), chunk(1, "乙", 0.9), chunk(2, "丙", 0.7)]
    assert [item.id for item in diversify(chunks, top_k=2, diversity=0.0)] == ["c1", "c2"]


def test_diversity_prefers_novel_chunk_over_near_duplicates():
    chunks = [
        chunk(0, DUP, 0.95),
        chunk(1, DUP, 0.94),
        chunk(2, DUP, 0.93),
        chunk(3, NOVEL, 0.80),
    ]
    selected = diversify(chunks, top_k=2, diversity=0.6)
    assert [item.id for item in selected] == ["c0", "c3"]
    assert selected[0].score == 0.95
    assert selected[1].score == 0.80


def test_diversity_handles_empty_and_single_item_pools():
    assert diversify([], top_k=5, diversity=0.5) == []
    only = chunk(0, DUP, 0.9)
    assert diversify([only], top_k=5, diversity=0.5) == [only]
    assert diversify([only], top_k=0, diversity=0.5) == []


class FixedRetriever:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def retrieve(self, query, *, top_k=5, threshold=None, filters=None):
        self.calls.append({"query": query, "top_k": top_k, "threshold": threshold, "filters": filters})
        pool = [
            chunk(0, DUP, 0.90),
            chunk(1, DUP, 0.89),
            chunk(2, NOVEL, 0.85),
            chunk(3, "办公用品采购需在系统中提交申请。", 0.50),
        ]
        return pool[:top_k]


def test_retrieval_api_overfetches_and_diversifies():
    container = fake_container(Settings(), with_ingestion=False)
    retriever = FixedRetriever()
    container.vector_retriever = retriever
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={"query": "报销制度", "top_k": 2, "diversity": 0.6, "threshold": 0.0},
        )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["diversity"] == 0.6
    assert data["top_k"] == 2
    assert retriever.calls[0]["top_k"] == 8
    assert [hit["id"] for hit in data["hits"]] == ["c0", "c2"]


def test_retrieval_api_without_diversity_does_not_overfetch_and_rejects_invalid_value():
    container = fake_container(Settings(), with_ingestion=False)
    retriever = FixedRetriever()
    container.vector_retriever = retriever
    with TestClient(create_app(container.settings, container=container)) as client:
        normal = client.post("/api/v1/retrieval/search", json={"query": "报销制度", "top_k": 2})
        invalid = client.post("/api/v1/retrieval/search", json={"query": "报销制度", "diversity": 1.5})
    assert normal.status_code == 200
    assert normal.json()["data"]["diversity"] == 0.0
    assert retriever.calls[0]["top_k"] == 2
    assert invalid.status_code == 422
