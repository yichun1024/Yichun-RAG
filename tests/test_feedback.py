"""Answer feedback API tests (in-memory repository)."""

from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.main import create_app
from tests.helpers import fake_container

PAYLOAD = {
    "question": "报销需要\u200b什么材料？",
    "answer": "需要提供发票 [1]。",
    "rating": "up",
    "mode": "hybrid",
    "comment": "  回答准确  ",
    "sources": ["chunk-1", " chunk-2 ", ""],
}


def make_client() -> TestClient:
    container = fake_container(Settings(), with_ingestion=False)
    return TestClient(create_app(container.settings, container=container))


def test_submit_feedback_sanitizes_and_persists():
    with make_client() as client:
        response = client.post("/api/v1/feedback", json=PAYLOAD)
        assert response.status_code == 200
        data = response.json()["data"]
        assert data["id"]
        assert data["rating"] == "up"
        assert data["question"] == "报销需要什么材料？"
        assert data["comment"] == "回答准确"
        assert data["source_ids"] == ["chunk-1", "chunk-2"]
        assert data["mode"] == "hybrid"

        stats = client.get("/api/v1/feedback/stats").json()["data"]
    assert stats == {"total": 1, "up": 1, "down": 0, "up_rate": 1.0}


def test_feedback_stats_aggregate_ratings():
    with make_client() as client:
        assert client.post("/api/v1/feedback", json=PAYLOAD).status_code == 200
        down = {**PAYLOAD, "rating": "down", "comment": "引用不准确"}
        assert client.post("/api/v1/feedback", json=down).status_code == 200
        stats = client.get("/api/v1/feedback/stats").json()["data"]
    assert stats == {"total": 2, "up": 1, "down": 1, "up_rate": 0.5}


def test_feedback_stats_empty():
    with make_client() as client:
        stats = client.get("/api/v1/feedback/stats").json()["data"]
    assert stats == {"total": 0, "up": 0, "down": 0, "up_rate": 0.0}


def test_feedback_rejects_invalid_rating_and_blank_content():
    with make_client() as client:
        invalid = client.post("/api/v1/feedback", json={**PAYLOAD, "rating": "meh"})
        blank_answer = client.post("/api/v1/feedback", json={**PAYLOAD, "answer": "   "})
        hidden_question = client.post("/api/v1/feedback", json={**PAYLOAD, "question": "\u200b"})
    assert invalid.status_code == 422
    assert blank_answer.status_code == 400
    assert hidden_question.status_code == 400
