from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container


class FakeStorage:
    def __init__(self):
        self.objects: dict[str, tuple[bytes, str]] = {}

    async def put_object(self, object_name: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.objects[object_name] = (data, content_type)
        return object_name

    async def presigned_url(self, object_name: str, expires_seconds: int = 3600) -> str:
        return f"https://minio.local/rag-files/{object_name}?expires={expires_seconds}"


def make_client(**kwargs) -> TestClient:
    container = fake_container(Settings(**kwargs), with_ingestion=False, object_storage=FakeStorage())
    return TestClient(create_app(container.settings, container=container))


def test_upload_and_download_url():
    client = make_client()
    with client:
        upload = client.post(
            "/api/v1/files",
            files={"file": ("我的 报告.txt", b"hello minio", "text/plain")},
        )
        assert upload.status_code == 200
        data = upload.json()["data"]
        assert data["size"] == 11
        assert data["object_name"].endswith("_我的_报告.txt")
        object_name = data["object_name"]

        url = client.get(f"/api/v1/files/{object_name}/download-url", params={"expires": 120})
        assert url.status_code == 200
        assert object_name in url.json()["data"]["url"]
        assert url.json()["data"]["expires_seconds"] == 120


def test_upload_empty_and_too_large():
    client = make_client(max_upload_mb=1)
    with client:
        empty = client.post("/api/v1/files", files={"file": ("empty.txt", b"", "text/plain")})
        assert empty.status_code == 400
        large = client.post(
            "/api/v1/files", files={"file": ("big.bin", b"x" * (1024 * 1024 + 1), "application/octet-stream")}
        )
        assert large.status_code == 413
        assert large.json()["code"] == 41300


def test_upload_returns_503_without_storage():
    container = fake_container(Settings(), with_ingestion=False)
    container.object_storage = None
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/files", files={"file": ("a.txt", b"x", "text/plain")})
    assert response.status_code == 503


def test_download_url_validates_expires_and_object_name():
    client = make_client()
    with client:
        bad_expires = client.get("/api/v1/files/a.txt/download-url", params={"expires": 5})
        assert bad_expires.status_code == 422
