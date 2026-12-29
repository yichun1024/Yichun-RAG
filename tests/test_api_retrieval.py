from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container


def make_client(**kwargs) -> TestClient:
    container = fake_container(Settings(), **kwargs)
    return TestClient(create_app(container.settings, container=container))


SAMPLE = (
    "差旅报销制度：员工出差产生的交通费和住宿费可以报销，报销时必须提供发票。差旅报销申请需在出差结束后十五天内提交。"
).encode()


def test_retrieval_search_endpoint():
    with make_client() as client:
        upload = client.post("/api/v1/documents", files={"file": ("expense.txt", SAMPLE, "text/plain")})
        assert upload.status_code == 200

        response = client.post("/api/v1/retrieval/search", json={"query": "报销发票", "top_k": 3, "threshold": 0.05})
        assert response.status_code == 200
        data = response.json()["data"]
        assert data["count"] == len(data["hits"]) >= 1
        assert data["hits"][0]["metadata"]["file_name"] == "expense.txt"
        assert data["top_k"] == 3

        filtered = client.post(
            "/api/v1/retrieval/search",
            json={"query": "报销", "threshold": 0.0, "filters": {"file_name": "other.txt"}},
        )
        assert filtered.json()["data"]["count"] == 0


def test_retrieval_request_validation():
    with make_client() as client:
        assert client.post("/api/v1/retrieval/search", json={"query": ""}).status_code == 422
        assert client.post("/api/v1/retrieval/search", json={"query": "x", "top_k": 0}).status_code == 422
        assert client.post("/api/v1/retrieval/search", json={"query": "x", "threshold": 1.5}).status_code == 422


def test_retrieval_returns_503_without_llm():
    container = fake_container(Settings())
    container.vector_retriever = None
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/retrieval/search", json={"query": "hello"})
    assert response.status_code == 503
