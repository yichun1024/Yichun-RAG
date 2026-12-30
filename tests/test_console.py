"""Built-in web console tests."""

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container


def make_client() -> TestClient:
    container = fake_container(Settings(), with_ingestion=False)
    return TestClient(create_app(container.settings, container=container))


def test_console_page_is_served_with_expected_wiring():
    with make_client() as client:
        response = client.get("/console")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "Yichun-RAG 控制台" in body
    for marker in (
        "/documents/batch",
        "/retrieval/search",
        "/chat",
        "/feedback",
        "/chat/presets",
        "X-API-Key",
        "getReader",
        "stream: true",
    ):
        assert marker in body


def test_root_advertises_console_and_docs():
    with make_client() as client:
        payload = client.get("/").json()
    assert payload["data"]["docs"] == "/docs"
    assert payload["data"]["console"] == "/console"
