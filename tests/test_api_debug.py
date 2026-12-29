from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app


def test_debug_endpoints_hidden_when_disabled():
    app = create_app(Settings(debug_endpoints=False))
    with TestClient(app) as client:
        response = client.post("/api/v1/debug/parse", files={"file": ("a.txt", b"hello", "text/plain")})
    assert response.status_code == 404
    assert response.json()["code"] == 40400


def test_debug_parse_and_clean_enabled():
    app = create_app(Settings(debug_endpoints=True))
    content = "第一段\r\n\r\n第一段\r\n第二段".encode()
    with TestClient(app) as client:
        parsed = client.post("/api/v1/debug/parse", files={"file": ("demo.txt", content, "text/plain")})
        cleaned = client.post("/api/v1/debug/clean", files={"file": ("demo.txt", content, "text/plain")})
    assert parsed.status_code == 200
    body = parsed.json()
    assert body["code"] == 0
    assert body["data"]["document_count"] == 1
    assert body["data"]["documents"][0]["metadata"]["file_type"] == "text"

    assert cleaned.status_code == 200
    data = cleaned.json()["data"]
    assert data["documents"][0]["text"] == "第一段\n第二段"
    assert data["after_chars"] < data["before_chars"]


def test_debug_parse_unsupported_format():
    app = create_app(Settings(debug_endpoints=True))
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/debug/parse", files={"file": ("a.bin", b"\x00\x01", "application/octet-stream")}
        )
    assert response.status_code == 400
    assert response.json()["code"] == 40000
