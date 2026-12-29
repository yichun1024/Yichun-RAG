from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

TXT = b"hello world"


def make_client(**overrides) -> TestClient:
    settings = Settings(**overrides)
    container = fake_container(settings)
    return TestClient(create_app(settings, container=container))


def test_api_key_protection():
    with make_client(api_keys="secret-1, secret-2") as client:
        assert client.get("/health/live").status_code == 200
        unauthorized = client.get("/api/v1/documents")
        assert unauthorized.status_code == 401
        assert unauthorized.json()["code"] == 40100
        assert "API key" in unauthorized.json()["message"]
        wrong = client.get("/api/v1/documents", headers={"X-API-Key": "wrong"})
        assert wrong.status_code == 401
        ok = client.get("/api/v1/documents", headers={"X-API-Key": "secret-2"})
        assert ok.status_code == 200
        bearer = client.get("/api/v1/documents", headers={"Authorization": "Bearer secret-1"})
        assert bearer.status_code == 200


def test_auth_disabled_when_no_keys_configured():
    with make_client(api_keys="") as client:
        assert client.get("/api/v1/documents").status_code == 200


def test_rate_limiter_returns_429():
    with make_client(rate_limit_rpm=2) as client:
        assert client.get("/api/v1/documents").status_code == 200
        assert client.get("/api/v1/documents").status_code == 200
        limited = client.get("/api/v1/documents")
        assert limited.status_code == 429
        assert limited.json()["code"] == 42900
        # Health checks are exempt from rate limiting
        assert client.get("/health/live").status_code == 200


def test_cors_headers_present():
    with make_client(cors_origins="http://ui.example.com") as client:
        response = client.options(
            "/api/v1/documents",
            headers={
                "Origin": "http://ui.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://ui.example.com"


def test_upload_validation_magic_bytes_and_size():
    with make_client(max_upload_mb=1) as client:
        fake_pdf = client.post("/api/v1/documents", files={"file": ("fake.pdf", b"not a pdf", "application/pdf")})
        assert fake_pdf.status_code == 400
        assert "does not match" in fake_pdf.json()["message"]

        fake_docx = client.post(
            "/api/v1/documents", files={"file": ("fake.docx", b"plain text", "application/octet-stream")}
        )
        assert fake_docx.status_code == 400

        binary_txt = client.post("/api/v1/documents", files={"file": ("bad.txt", b"hello\x00world", "text/plain")})
        assert binary_txt.status_code == 400

        too_large = client.post(
            "/api/v1/documents", files={"file": ("big.txt", b"a" * (1024 * 1024 + 1), "text/plain")}
        )
        assert too_large.status_code == 413

        ok = client.post("/api/v1/documents", files={"file": ("ok.txt", TXT, "text/plain")})
        assert ok.status_code == 200


def test_generic_upload_validates_image_magic():
    class Storage:
        async def put_object(self, object_name, data, content_type="application/octet-stream"):
            return object_name

        async def presigned_url(self, object_name, expires_seconds=3600):
            return f"https://minio.local/{object_name}"

    container = fake_container(Settings(), with_ingestion=False, object_storage=Storage())
    with TestClient(create_app(container.settings, container=container)) as client:
        fake_png = client.post("/api/v1/files", files={"file": ("fake.png", b"not png", "image/png")})
        assert fake_png.status_code == 400
        real_png = b"\x89PNG\r\n\x1a\n" + b"0" * 20
        assert client.post("/api/v1/files", files={"file": ("ok.png", real_png, "image/png")}).status_code == 200
