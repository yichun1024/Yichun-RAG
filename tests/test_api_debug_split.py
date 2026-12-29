from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app


def test_debug_split_endpoint():
    app = create_app(Settings(debug_endpoints=True))
    content = ("第一句内容。第二句内容。第三句内容。第四句内容。").encode()
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/debug/split",
            files={"file": ("demo.txt", content, "text/plain")},
            data={"strategy": "overlap", "chunk_size": "16", "overlap": "4"},
        )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["strategy"] == "overlap"
    assert data["chunk_count"] == len(data["chunks"]) >= 2
    assert data["chunks"][0]["index"] == 0
    assert data["chunks"][0]["metadata"]["file_name"] == "demo.txt"


def test_debug_split_unknown_strategy():
    app = create_app(Settings(debug_endpoints=True))
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/debug/split",
            files={"file": ("demo.txt", b"hello world", "text/plain")},
            data={"strategy": "nope"},
        )
    assert response.status_code == 400
    assert "Unknown splitter" in response.json()["message"]
