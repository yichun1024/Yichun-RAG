from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

SAMPLE = (
    "差旅报销制度：员工出差产生的交通费和住宿费可以报销，报销时必须提供发票。"
    "报销申请需在出差结束后十五天内提交财务审核，逾期不予受理。"
    "住宿标准为一线城市每晚六百元，其他城市每晚四百元。"
    "高铁二等座和经济舱机票可以凭票实报实销。"
).encode()


def make_client(**kwargs) -> TestClient:
    container = fake_container(Settings(), with_chat=True, with_keyword=True, **kwargs)
    return TestClient(create_app(container.settings, container=container))


def test_retrieval_keyword_and_hybrid_modes():
    with make_client() as client:
        assert (
            client.post("/api/v1/documents", files={"file": ("expense.txt", SAMPLE, "text/plain")}).status_code == 200
        )

        keyword = client.post("/api/v1/retrieval/search", json={"query": "发票", "mode": "keyword", "top_k": 5})
        assert keyword.status_code == 200
        keyword_data = keyword.json()["data"]
        assert keyword_data["mode"] == "keyword"
        assert keyword_data["count"] >= 1
        assert keyword_data["hits"][0]["source"] == "keyword"

        hybrid = client.post(
            "/api/v1/retrieval/search", json={"query": "报销发票", "mode": "hybrid", "threshold": 0.0, "top_k": 5}
        )
        assert hybrid.status_code == 200
        hybrid_data = hybrid.json()["data"]
        assert hybrid_data["mode"] == "hybrid"
        assert hybrid_data["count"] >= 1
        assert all(hit["source"] == "hybrid" for hit in hybrid_data["hits"])

        reranked = client.post(
            "/api/v1/retrieval/search",
            json={"query": "报销发票", "mode": "hybrid", "rerank": True, "threshold": 0.0, "top_k": 2},
        )
        assert reranked.status_code == 200
        rerank_data = reranked.json()["data"]
        assert rerank_data["rerank"] is True
        assert rerank_data["count"] <= 2
        assert all(hit["source"] == "rerank" for hit in rerank_data["hits"])


def test_hybrid_chat_mode():
    with make_client() as client:
        assert (
            client.post("/api/v1/documents", files={"file": ("expense.txt", SAMPLE, "text/plain")}).status_code == 200
        )
        response = client.post("/api/v1/chat", json={"question": "报销发票", "mode": "hybrid", "threshold": 0.0})
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["mode"] == "hybrid"
    assert data["sources"]
    assert data["answer"]


def test_hybrid_mode_unavailable_without_keyword_store():
    container = fake_container(Settings(), with_chat=True, with_keyword=False)
    container.keyword_store = None
    container.hybrid_retriever = None
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/retrieval/search", json={"query": "报销", "mode": "hybrid"})
    assert response.status_code == 503


def test_invalid_retrieval_mode_rejected():
    with make_client() as client:
        response = client.post("/api/v1/retrieval/search", json={"query": "报销", "mode": "nope"})
    assert response.status_code == 422
