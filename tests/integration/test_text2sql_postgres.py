"""Text2SQL integration test against local PostgreSQL (skipped when unreachable)."""

import pytest

from rag_service.generation.text2sql import Text2SqlService
from tests.fakes import ScriptedChatModel

pytestmark = pytest.mark.integration


async def test_schema_introspection_and_readonly_select(pg_repository):
    chat = ScriptedChatModel(["SELECT 1 AS one, 'ok' AS status"])
    service = Text2SqlService(chat_model=chat, database=pg_repository.database, max_rows=10)
    schema = await service.get_schema()
    assert "CREATE TABLE public.documents" in schema
    assert "content_hash" in schema
    result = await service.answer("查询一个常量")
    assert result.sql == "SELECT 1 AS one, 'ok' AS status\nLIMIT 10"
    assert result.columns == ["one", "status"]
    assert result.rows == [[1, "ok"]]
    prompt = chat.calls[0]["messages"][0].content
    assert "CREATE TABLE public.documents" in prompt
