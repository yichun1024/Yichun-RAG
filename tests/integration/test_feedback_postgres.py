"""Integration test for feedback persistence; skipped when PostgreSQL is unreachable."""

import uuid

import pytest

from rag_service.domain.models import FeedbackRecord

pytestmark = pytest.mark.integration


async def test_feedback_roundtrip_and_stats(pg_repository):
    before = await pg_repository.feedback_stats()
    record = FeedbackRecord(
        id=uuid.uuid4().hex,
        question="报销需要什么材料？",
        answer="需要提供发票 [1]。",
        rating="up",
        mode="hybrid",
        comment="回答准确",
        source_ids=["chunk-1"],
    )
    try:
        saved = await pg_repository.add_feedback(record)
        assert saved.id == record.id
        after = await pg_repository.feedback_stats()
        assert after.total == before.total + 1
        assert after.up == before.up + 1
        assert after.down == before.down
        expected_rate = round(after.up / after.total, 4) if after.total else 0.0
        assert after.up_rate == expected_rate
    finally:
        assert await pg_repository.delete_feedback(record.id) is True
    assert await pg_repository.feedback_stats() == before
