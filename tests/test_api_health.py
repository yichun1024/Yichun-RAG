import asyncio

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.core.exceptions import AppError
from rag_service.main import create_app
from tests.helpers import fake_container


def make_client(**overrides) -> TestClient:
    return TestClient(create_app(Settings(**overrides), container=fake_container(Settings(**overrides))))


def test_health_live_envelope_and_request_id():
    with make_client() as client:
        response = client.get("/health/live", headers={"X-Request-ID": "req-123"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-123"
    body = response.json()
    assert body["code"] == 0
    assert body["message"] == "ok"
    assert body["request_id"] == "req-123"
    assert body["data"]["status"] == "alive"
    assert body["data"]["service"] == "Yichun-RAG"


def test_health_ready():
    with make_client() as client:
        body = client.get("/health/ready").json()
    assert body["data"]["status"] == "ready"
    assert body["data"]["checks"] == {"application": "ok"}


class FakeDatabase:
    def __init__(self, *, error: Exception | None = None, delay: float = 0.0) -> None:
        self.error = error
        self.delay = delay
        self.pings = 0

    async def ping(self) -> None:
        self.pings += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error

    async def dispose(self) -> None:
        return None


def test_health_ready_checks_database_successfully():
    settings = Settings()
    container = fake_container(settings)
    container.database = FakeDatabase()  # type: ignore[assignment]
    with TestClient(create_app(settings, container=container)) as client:
        response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json()["data"] == {
        "status": "ready",
        "checks": {"application": "ok", "database": "ok"},
        "version": settings.app_version,
    }
    assert container.database.pings == 1


def test_health_ready_returns_503_when_database_unavailable():
    settings = Settings()
    container = fake_container(settings)
    container.database = FakeDatabase(error=RuntimeError("connection refused"))  # type: ignore[assignment]
    with TestClient(create_app(settings, container=container)) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == 0
    assert body["data"]["status"] == "degraded"
    assert body["data"]["checks"]["database"] == "unavailable"


def test_health_ready_times_out_slow_dependency():
    settings = Settings(health_timeout_seconds=0.05)
    container = fake_container(settings)
    container.database = FakeDatabase(delay=1.0)  # type: ignore[assignment]
    with TestClient(create_app(settings, container=container)) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["data"]["checks"]["database"] == "unavailable"


def test_unknown_route_returns_unified_404():
    with make_client() as client:
        response = client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert body["code"] == 40404
    assert body["data"] is None
    assert body["request_id"]


def test_app_error_handler():
    app = create_app(Settings())

    @app.get("/boom")
    async def boom():
        raise AppError("custom failure", details={"field": "x"}, code=40001)

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/boom")
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 40001
    assert body["message"] == "custom failure"
    assert body["data"] == {"field": "x"}


def test_validation_error_handler():
    app = create_app(Settings())

    @app.get("/items")
    async def items(limit: int):
        return {"limit": limit}

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/items?limit=abc")
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == 42200
    assert body["message"] == "Request validation failed"
    assert isinstance(body["data"], list)


def test_unhandled_error_is_wrapped():
    app = create_app(Settings(debug=False))

    @app.get("/crash")
    async def crash():
        raise RuntimeError("secret detail")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/crash")
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 50000
    assert body["message"] == "Internal server error"
    assert body["data"] is None
