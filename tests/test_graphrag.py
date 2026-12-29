from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.generation.graphrag import GraphRagService
from rag_service.main import create_app
from tests.fakes import FakeChatModel
from tests.helpers import fake_container

CONTEXT = "电影《英雄》（2002）的导演是张艺谋，他还执导过：影、十面埋伏。"


class FakeGraphStore:
    def __init__(self):
        self.loaded = False
        self.queried: list[str] = []

    async def load_demo(self):
        self.loaded = True
        return {"movies": 5, "directors": 2}

    async def get_director_movies_context(self, movie_name: str) -> str:
        self.queried.append(movie_name)
        return CONTEXT if movie_name == "英雄" else ""


async def test_graphrag_service_answers_from_context():
    store = FakeGraphStore()
    chat = FakeChatModel(answer="张艺谋还执导过《影》和《十面埋伏》[上下文]。")
    service = GraphRagService(store, chat)
    result = await service.ask("英雄")
    assert "张艺谋" in result.context
    assert result.answer.startswith("张艺谋还执导过")
    prompt = chat.calls[0]["messages"]
    assert prompt[0].role == "system"
    assert CONTEXT in prompt[1].content
    assert "英雄的导演还执导过哪些电影？" in prompt[1].content


async def test_graphrag_service_handles_missing_movie_without_llm():
    store = FakeGraphStore()
    chat = FakeChatModel()
    result = await GraphRagService(store, chat).ask("不存在的电影")
    assert "没有找到" in result.answer
    assert result.context == ""
    assert chat.calls == []


def test_graph_endpoints():
    store = FakeGraphStore()
    container = fake_container(Settings(), llm=FakeChatModel(answer="导演是张艺谋。"), graph_store=store)
    with TestClient(create_app(container.settings, container=container)) as client:
        init = client.post("/api/v1/graph/init")
        assert init.status_code == 200
        assert init.json()["data"]["loaded"] == {"movies": 5, "directors": 2}
        assert store.loaded is True

        ask = client.get("/api/v1/graph/ask", params={"movie_name": "英雄"})
        assert ask.status_code == 200
        data = ask.json()["data"]
        assert data["movie_name"] == "英雄"
        assert data["answer"] == "导演是张艺谋。"
        assert "张艺谋" in data["context"]

        missing = client.get("/api/v1/graph/ask", params={"movie_name": "未知"})
        assert missing.status_code == 200
        assert "没有找到" in missing.json()["data"]["answer"]


def test_graph_endpoint_returns_503_when_unconfigured():
    container = fake_container(Settings(), with_ingestion=False)
    with TestClient(create_app(container.settings, container=container)) as client:
        assert client.get("/api/v1/graph/ask", params={"movie_name": "英雄"}).status_code == 503
        assert client.post("/api/v1/graph/init").status_code == 503
