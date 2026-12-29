from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

SAMPLE = (
    "# 员工手册\n"
    "第一章：年假制度。员工入职满一年可享受五天年假。"
    "第二章：报销制度。差旅报销需要提供发票。"
    "第三章：考勤制度。每日上午九点前打卡。"
).encode()


def make_client(**kwargs) -> TestClient:
    container = fake_container(Settings(debug_endpoints=True), **kwargs)
    return TestClient(create_app(container.settings, container=container))


def test_upload_list_detail_and_delete_document():
    with make_client() as client:
        upload = client.post("/api/v1/documents", files={"file": ("handbook.md", SAMPLE, "text/markdown")})
        assert upload.status_code == 200
        result = upload.json()["data"]
        assert result["status"] == "completed"
        assert result["chunk_count"] >= 1
        document_id = result["document_id"]

        duplicate = client.post("/api/v1/documents", files={"file": ("copy.md", SAMPLE, "text/markdown")})
        assert duplicate.status_code == 200
        assert duplicate.json()["data"]["skipped"] is True
        assert duplicate.json()["data"]["document_id"] == document_id

        listed = client.get("/api/v1/documents")
        assert listed.status_code == 200
        payload = listed.json()["data"]
        assert payload["total"] == 1
        assert payload["items"][0]["id"] == document_id

        detail = client.get(f"/api/v1/documents/{document_id}")
        assert detail.status_code == 200
        detail_data = detail.json()["data"]
        assert detail_data["document"]["file_name"] == "handbook.md"
        assert len(detail_data["chunks"]) == result["chunk_count"]
        assert detail_data["chunks"][0]["chunk_index"] == 0

        deleted = client.delete(f"/api/v1/documents/{document_id}")
        assert deleted.status_code == 200
        assert deleted.json()["data"]["deleted"] is True
        missing = client.get(f"/api/v1/documents/{document_id}")
        assert missing.status_code == 404
        assert missing.json()["code"] == 40400


def test_upload_with_custom_splitter_and_validation_error():
    with make_client() as client:
        ok = client.post(
            "/api/v1/documents",
            files={"file": ("notes.txt", "第一句内容。第二句内容。第三句内容。".encode(), "text/plain")},
            data={"splitter": "recursive", "chunk_size": "12", "chunk_overlap": "2"},
        )
        assert ok.status_code == 200
        assert ok.json()["data"]["status"] == "completed"
        bad = client.post(
            "/api/v1/documents",
            files={"file": ("notes2.txt", b"some content here", "text/plain")},
            data={"splitter": "nope"},
        )
        assert bad.status_code == 400
        assert "Unknown splitter" in bad.json()["message"]


def test_upload_unsupported_format_returns_400():
    with make_client() as client:
        response = client.post(
            "/api/v1/documents", files={"file": ("data.bin", b"\x00\x01\x02", "application/octet-stream")}
        )
    assert response.status_code == 400


def test_upload_returns_503_without_llm_configuration():
    container = fake_container(Settings(), with_ingestion=False)
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/documents", files={"file": ("a.txt", b"hello", "text/plain")})
    assert response.status_code == 503
    assert response.json()["code"] == 50300


def test_delete_missing_document_returns_404():
    with make_client() as client:
        response = client.delete("/api/v1/documents/not-exist")
    assert response.status_code == 404
