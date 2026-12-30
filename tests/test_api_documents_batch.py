"""Batch document upload tests."""

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

DOC_A = "差旅报销制度：出差报销必须提供发票，报销申请需在十五天内提交。"
DOC_B = "年假制度：入职满一年可享受五天年假，申请需提前三天提交。"


def make_client(**settings_overrides) -> TestClient:
    container = fake_container(Settings(**settings_overrides))
    return TestClient(create_app(container.settings, container=container))


def test_batch_upload_reports_per_file_results():
    with make_client() as client:
        response = client.post(
            "/api/v1/documents/batch",
            files=[
                ("files", ("handbook.txt", DOC_A.encode(), "text/plain")),
                ("files", ("leave.md", DOC_B.encode(), "text/markdown")),
                ("files", ("malware.exe", b"MZ\x00\x01", "application/octet-stream")),
                ("files", ("handbook-copy.txt", DOC_A.encode(), "text/plain")),
            ],
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert data["total"] == 4
        assert data["succeeded"] == 3
        assert data["failed"] == 1
        items = data["items"]
        assert [item["ok"] for item in items] == [True, True, False, True]
        assert items[0]["chunk_count"] >= 1
        assert items[0]["skipped"] is False
        assert items[2]["code"] == 40000
        assert "Unsupported file format" in items[2]["error"]
        assert items[3]["skipped"] is True
        assert items[3]["document_id"] == items[0]["document_id"]

        listing = client.get("/api/v1/documents").json()["data"]
    assert listing["total"] == 2


def test_batch_upload_rejects_too_many_files():
    with make_client(max_batch_files=2) as client:
        response = client.post(
            "/api/v1/documents/batch",
            files=[("files", (f"doc{i}.txt", f"内容{i}".encode(), "text/plain")) for i in range(3)],
        )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == 40000
    assert "Too many files" in body["message"]


def test_batch_upload_isolates_oversized_file():
    with make_client(max_upload_mb=1) as client:
        response = client.post(
            "/api/v1/documents/batch",
            files=[
                ("files", ("small.txt", DOC_A.encode(), "text/plain")),
                ("files", ("big.txt", b"x" * (1024 * 1024 + 1), "text/plain")),
            ],
        )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["succeeded"] == 1
    assert data["failed"] == 1
    assert data["items"][1]["code"] == 41300


def test_batch_upload_requires_ingestion_service():
    container = fake_container(Settings(), with_ingestion=False)
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/documents/batch", files=[("files", ("a.txt", DOC_A.encode(), "text/plain"))])
    assert response.status_code == 503
