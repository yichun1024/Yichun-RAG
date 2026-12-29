import json

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

SAMPLE = (
    "差旅报销制度：员工出差产生的交通费和住宿费可以报销，报销时必须提供发票。报销申请需在出差结束后十五天内提交。"
).encode()


def make_client(**kwargs) -> TestClient:
    container = fake_container(Settings(), with_chat=True, **kwargs)
    return TestClient(create_app(container.settings, container=container))


def upload(client: TestClient) -> None:
    response = client.post("/api/v1/documents", files={"file": ("expense.txt", SAMPLE, "text/plain")})
    assert response.status_code == 200


def test_chat_non_stream_returns_answer_and_sources():
    with make_client() as client:
        upload(client)
        response = client.post("/api/v1/chat", json={"question": "报销需要提供发票吗？", "threshold": 0.05})
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    data = body["data"]
    assert data["answer"] == "根据资料回答：这是测试答案 [1]"
    assert data["mode"] == "naive"
    assert data["sources"][0]["file_name"] == "expense.txt"


def test_chat_stream_emits_sse_events():
    with make_client() as client:
        upload(client)
        events = []
        with client.stream(
            "POST",
            "/api/v1/chat",
            json={"question": "报销需要提供发票吗？", "threshold": 0.05, "stream": True},
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
    types = [event["type"] for event in events]
    assert types[0] == "sources"
    assert types[-1] == "done"
    assert "token" in types
    assert events[0]["sources"][0]["file_name"] == "expense.txt"
    answer = "".join(event["content"] for event in events if event["type"] == "token")
    assert answer == "根据资料回答：这是测试答案 [1]"


def test_chat_stream_no_hits_returns_done_without_tokens_from_llm():
    with make_client() as client:
        upload(client)
        events = []
        with client.stream(
            "POST",
            "/api/v1/chat",
            json={"question": "量子计算机原理", "threshold": 0.999, "stream": True},
        ) as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
    assert events[0]["type"] == "sources" and events[0]["sources"] == []
    assert events[1] == {"type": "token", "content": "没有找到相关信息"}
    assert events[-1]["type"] == "done"


def test_chat_validation_and_missing_llm():
    with make_client() as client:
        assert client.post("/api/v1/chat", json={"question": ""}).status_code == 422
    container = fake_container(Settings(), with_chat=False)
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/chat", json={"question": "hello"})
    assert response.status_code == 503
