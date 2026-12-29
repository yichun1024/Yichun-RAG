from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.generation.ask_service import AskService
from rag_service.main import create_app
from tests.fakes import ScriptedChatModel
from tests.helpers import fake_container

SAMPLE = (
    "差旅报销制度：员工出差产生的交通费和住宿费可以报销，报销时必须提供发票。"
    "报销申请需在出差结束后十五天内提交财务审核。住宿标准为一线城市每晚六百元。"
).encode()

GRAPH_CONTEXT = "电影《英雄》（2002）的导演是张艺谋，他还执导过：影、十面埋伏。"


class FakeGraphStore:
    async def load_demo(self):
        return {"movies": 5, "directors": 2}

    async def get_director_movies_context(self, movie_name: str) -> str:
        return GRAPH_CONTEXT if movie_name == "英雄" else ""

    async def get_context_for_question(self, question: str) -> str:
        return GRAPH_CONTEXT if "英雄" in question else ""


class FakeSqlService:
    async def answer(self, question: str):
        from rag_service.generation.text2sql import Text2SqlResult

        return Text2SqlResult(sql="SELECT count(*) AS total FROM documents\nLIMIT 100", columns=["total"], rows=[[3]])


def test_ask_endpoint_vector_route():
    container = fake_container(Settings(rag_threshold=0.0), with_chat=True, with_keyword=True)
    with TestClient(create_app(container.settings, container=container)) as client:
        assert (
            client.post("/api/v1/documents", files={"file": ("expense.txt", SAMPLE, "text/plain")}).status_code == 200
        )
        response = client.post("/api/v1/ask", json={"question": "报销需要提供发票吗"})
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["route"] == "VECTOR"
    assert data["sources"]
    assert data["fallback"] is False


def test_ask_endpoint_graph_route():
    chat = ScriptedChatModel(["GRAPH", "张艺谋还执导过《影》和《十面埋伏》。"])
    container = fake_container(Settings(), llm=chat, graph_store=FakeGraphStore(), with_ingestion=False)
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/ask", json={"question": "英雄的导演还执导过哪些电影？"})
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["route"] == "GRAPH"
    assert data["graph_context"] == GRAPH_CONTEXT
    assert "张艺谋" in data["answer"]


def test_ask_endpoint_relational_route():
    chat = ScriptedChatModel(["RELATIONAL"])
    container = fake_container(Settings(), llm=chat, with_ingestion=False)
    container.text2sql_service = FakeSqlService()
    container.ask_service = AskService(
        query_router=container.query_router,
        rag_service=container.rag_service,
        text2sql_service=container.text2sql_service,
    )
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/ask", json={"question": "数据库里一共有几篇文档？"})
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["route"] == "RELATIONAL"
    assert data["sql_result"]["rows"] == [[3]]
    assert "1 条结果" in data["answer"]


def test_ask_endpoint_returns_503_without_service():
    container = fake_container(Settings(), with_ingestion=False)
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/ask", json={"question": "问题"})
    assert response.status_code == 503
