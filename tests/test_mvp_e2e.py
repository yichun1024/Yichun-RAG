"""MVP end-to-end tests against in-memory adapters using the sample corpus."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

CORPUS = Path(__file__).parent.parent / "examples" / "corpus"


def build_client() -> tuple[TestClient, object]:
    container = fake_container(Settings(rag_top_k=3, rag_threshold=0.05), with_chat=True)
    client = TestClient(create_app(container.settings, container=container))
    return client, container


def upload_corpus(client: TestClient) -> dict[str, str]:
    ids: dict[str, str] = {}
    for path in sorted(CORPUS.glob("*.md")):
        response = client.post(
            "/api/v1/documents",
            files={"file": (path.name, path.read_bytes(), "text/markdown")},
            data={"splitter": "overlap", "chunk_size": "120", "chunk_overlap": "20"},
        )
        assert response.status_code == 200, response.text
        ids[path.name] = response.json()["data"]["document_id"]
    return ids


def test_mvp_upload_retrieve_answer_end_to_end():
    client, _ = build_client()
    with client:
        ids = upload_corpus(client)
        assert len(ids) == 3

        listed = client.get("/api/v1/documents").json()["data"]
        assert listed["total"] == 3

        answer = client.post(
            "/api/v1/chat",
            json={"question": "出差报销需要提供什么，多久内提交？", "top_k": 3, "threshold": 0.05},
        )
        assert answer.status_code == 200
        data = answer.json()["data"]
        assert data["answer"] == "根据资料回答：这是测试答案 [1]"
        files = {source["file_name"] for source in data["sources"]}
        assert "employee_handbook.md" in files or "expense_policy.md" in files
        assert data["sources"][0]["index"] == 1

        retrieval = client.post(
            "/api/v1/retrieval/search",
            json={"query": "年假申请需要提前几天", "threshold": 0.01, "filters": {"file_name": "employee_handbook.md"}},
        ).json()["data"]
        assert retrieval["count"] >= 1
        assert all(hit["metadata"]["file_name"] == "employee_handbook.md" for hit in retrieval["hits"])
        assert "年假" in retrieval["hits"][0]["text"]

        deleted = client.delete(f"/api/v1/documents/{ids['employee_handbook.md']}")
        assert deleted.json()["data"]["deleted"] is True
        after = client.post(
            "/api/v1/retrieval/search",
            json={"query": "年假", "threshold": 0.0, "filters": {"file_name": "employee_handbook.md"}},
        ).json()["data"]
        assert after["count"] == 0


def test_mvp_stream_end_to_end_with_history():
    client, _ = build_client()
    with client:
        upload_corpus(client)
        events = []
        with client.stream(
            "POST",
            "/api/v1/chat",
            json={
                "question": "那住宿标准是多少？",
                "threshold": 0.01,
                "stream": True,
                "history": [
                    {"role": "user", "content": "出差住宿怎么报销？"},
                    {"role": "assistant", "content": "需要提供发票并在 15 天内提交。"},
                ],
            },
        ) as response:
            assert response.status_code == 200
            for line in response.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        assert events[0]["type"] == "sources"
        assert events[-1]["type"] == "done"
        tokens = "".join(event["content"] for event in events if event["type"] == "token")
        assert tokens == "根据资料回答：这是测试答案 [1]"
