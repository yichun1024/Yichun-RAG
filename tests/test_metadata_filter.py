import pytest
from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.core.exceptions import BadRequestError
from rag_service.main import create_app
from rag_service.retrieval.metadata import build_metadata_filters, normalize_filters
from tests.helpers import fake_container


def test_normalize_filters_validates_and_coerces():
    assert normalize_filters(None) is None
    assert normalize_filters({}) is None
    assert normalize_filters({"file_name": "a.md", "tags": "hr", "page": 3, "empty": None}) == {
        "file_name": "a.md",
        "tags": ["hr"],
        "page": "3",
    }
    assert normalize_filters({"tags": ["hr", " policy ", ""]}) == {"tags": ["hr", "policy"]}
    assert build_metadata_filters(file_name="a.md", tags=["x"], doc_type="pdf") == {
        "file_name": "a.md",
        "tags": ["x"],
        "doc_type": "pdf",
    }


@pytest.mark.parametrize(
    "raw",
    [
        {"tags": 123},
        {"tags": ["ok", 1]},
        {"tags": []},
        {"page": {"nested": 1}},
        {"key": [1, 2]},
        {f"k{i}": "v" for i in range(21)},
    ],
)
def test_normalize_filters_rejects_invalid_payloads(raw):
    with pytest.raises(BadRequestError):
        normalize_filters(raw)


def make_client() -> TestClient:
    container = fake_container(Settings(), with_chat=True)
    return TestClient(create_app(container.settings, container=container))


A = "差旅报销制度：出差报销必须提供发票，并在十五天内提交申请。"
B = "年假制度：入职满一年享受五天年假，年假申请需提前三天提交。"


def test_metadata_retrieve_endpoint_filters_by_file_name():
    client = make_client()
    with client:
        client.post("/api/v1/documents", files={"file": ("expense.txt", A.encode(), "text/plain")})
        client.post("/api/v1/documents", files={"file": ("leave.txt", B.encode(), "text/plain")})
        response = client.get(
            "/api/v1/metadata/retrieve",
            params={"query": "制度", "file_name": "leave.txt", "threshold": "0.0", "top_k": "10"},
        )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["filters"] == {"file_name": "leave.txt"}
    assert data["count"] >= 1
    assert all(hit["metadata"]["file_name"] == "leave.txt" for hit in data["hits"])


def test_metadata_aware_chat_restricts_sources():
    client = make_client()
    with client:
        client.post("/api/v1/documents", files={"file": ("expense.txt", A.encode(), "text/plain")})
        client.post("/api/v1/documents", files={"file": ("leave.txt", B.encode(), "text/plain")})
        response = client.post(
            "/api/v1/chat",
            json={"question": "制度内容是什么", "threshold": 0.0, "filters": {"file_name": "leave.txt"}},
        )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["sources"]
    assert all(source["file_name"] == "leave.txt" for source in data["sources"])


def test_invalid_filters_return_400():
    client = make_client()
    with client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={"query": "制度", "filters": {"tags": {"bad": "object"}}},
        )
    assert response.status_code == 400
    assert response.json()["code"] == 40000
