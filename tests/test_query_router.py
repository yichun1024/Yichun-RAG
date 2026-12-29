from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from rag_service.retrieval.router import QueryRoute, QueryRouter, parse_route
from tests.fakes import ScriptedChatModel
from tests.helpers import fake_container


def test_parse_route_is_defensive():
    assert parse_route("GRAPH") == QueryRoute.GRAPH
    assert parse_route("  'relational'。 ") == QueryRoute.RELATIONAL
    assert parse_route("应该使用 VECTOR 数据库") == QueryRoute.VECTOR
    assert parse_route("无法确定") == QueryRoute.VECTOR
    assert parse_route("") == QueryRoute.VECTOR
    assert parse_route("先排除 GRAPH，答案是 VECTOR") == QueryRoute.GRAPH


async def test_query_router_uses_llm_and_falls_back_on_error():
    chat = ScriptedChatModel(["GRAPH"])
    router = QueryRouter(chat)
    assert await router.route("张艺谋还导演过哪些电影") == QueryRoute.GRAPH
    assert "张艺谋还导演过哪些电影" in chat.calls[0]["messages"][0].content

    class BrokenChat:
        async def chat(self, *args, **kwargs):
            raise RuntimeError("llm down")

    assert await QueryRouter(BrokenChat()).route("问题") == QueryRoute.VECTOR
    assert await router.route("   ") == QueryRoute.VECTOR


def test_route_endpoint():
    container = fake_container(Settings(), llm=ScriptedChatModel(["RELATIONAL"]))
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/router/route", json={"question": "上个月各部门报销总金额是多少"})
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["route"] == "RELATIONAL"
    assert data["question"] == "上个月各部门报销总金额是多少"


def test_route_endpoint_without_llm_returns_503():
    container = fake_container(Settings(), with_ingestion=False)
    container.query_router = None
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/router/route", json={"question": "问题"})
    assert response.status_code == 503
