from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

SAMPLE = (
    "差旅报销制度：员工出差产生的交通费和住宿费可以报销，报销时必须提供发票。"
    "报销申请需在出差结束后十五天内提交财务审核。住宿标准为一线城市每晚六百元。"
).encode()


def make_client() -> TestClient:
    container = fake_container(Settings(rag_top_k=3, rag_threshold=0.0), with_chat=True, with_keyword=True)
    return TestClient(create_app(container.settings, container=container))


def test_list_presets_endpoint():
    with make_client() as client:
        response = client.get("/api/v1/chat/presets")
    assert response.status_code == 200
    presets = {item["name"]: item for item in response.json()["data"]["presets"]}
    assert {"naive", "rewrite", "multi_query", "hybrid", "advanced", "multimodal"} <= set(presets)
    assert presets["advanced"]["hybrid"] is True
    assert presets["advanced"]["multi_query"] is True
    assert presets["multimodal"]["multimodal"] is True


def test_chat_with_advanced_preset_over_http():
    with make_client() as client:
        assert (
            client.post("/api/v1/documents", files={"file": ("expense.txt", SAMPLE, "text/plain")}).status_code == 200
        )
        response = client.post(
            "/api/v1/chat",
            json={"question": "报销发票", "mode": "advanced", "threshold": 0.0, "top_k": 2},
        )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["mode"] == "advanced"
    assert data["sources"]
    assert len(data["sources"]) <= 2


def test_unknown_preset_returns_400_and_router_route_still_available():
    with make_client() as client:
        bad = client.post("/api/v1/chat", json={"question": "你好", "mode": "does-not-exist"})
        route = client.post("/api/v1/router/route", json={"question": "年假有几天"})
    assert bad.status_code == 400
    assert "Unknown chat mode" in bad.json()["message"]
    assert route.status_code == 200
    assert route.json()["data"]["route"] in {"VECTOR", "GRAPH", "RELATIONAL"}
