from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

SAMPLE = (
    "差旅报销制度：员工出差产生的交通费和住宿费可以报销，报销时必须提供发票。"
    "报销申请需在出差结束后十五天内提交财务审核。住宿标准为一线城市每晚六百元。"
).encode()


def test_metrics_expose_http_retrieval_and_llm_usage():
    container = fake_container(Settings(rag_threshold=0.0), with_chat=True)
    with TestClient(create_app(container.settings, container=container)) as client:
        assert client.get("/health/live").status_code == 200
        assert (
            client.post("/api/v1/documents", files={"file": ("expense.txt", SAMPLE, "text/plain")}).status_code == 200
        )
        assert client.post("/api/v1/retrieval/search", json={"query": "报销", "threshold": 0.0}).status_code == 200
        assert client.post("/api/v1/chat", json={"question": "报销需要什么", "threshold": 0.0}).status_code == 200
        metrics_resp = client.get("/metrics")

    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]
    body = metrics_resp.text
    assert 'rag_http_requests_total{method="GET",path="/health/live",status="200"}' in body
    assert 'rag_retrieval_calls_total{mode="vector"} 1.0' in body
    assert 'rag_llm_tokens_total{mode="naive"} 10.0' in body
    assert "rag_request_duration_seconds_bucket" in body


def test_metrics_endpoint_is_not_protected_by_api_key_or_rate_limit():
    container = fake_container(Settings(api_keys="secret", rate_limit_rpm=1))
    with TestClient(create_app(container.settings, container=container)) as client:
        assert client.get("/metrics").status_code == 200
        assert client.get("/metrics").status_code == 200
        assert client.get("/api/v1/documents").status_code == 401
        assert client.get("/api/v1/documents", headers={"X-API-Key": "secret"}).status_code == 200
        limited = client.get("/api/v1/documents", headers={"X-API-Key": "secret"})
        assert limited.status_code == 429


def test_access_logs_include_request_id(capsys):
    container = fake_container(Settings())
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.get("/api/v1/documents", headers={"X-Request-ID": "trace-abc"})
    assert response.status_code == 200
    captured = capsys.readouterr()
    assert "request_completed" in captured.out
    assert "trace-abc" in captured.out
