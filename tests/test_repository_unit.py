from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from rag_service.infrastructure.db.models import ChunkRow
from rag_service.infrastructure.db.repository import PostgresRepository


def compile_filters(filters: dict | None) -> str:
    stmt = PostgresRepository._apply_filters(select(ChunkRow), filters)
    return str(stmt.compile(dialect=postgresql.dialect()))


def test_no_filters_is_noop():
    stmt = select(ChunkRow)
    assert PostgresRepository._apply_filters(stmt, None) is stmt
    assert PostgresRepository._apply_filters(stmt, {}) is stmt


def test_filters_compile_to_postgres_sql():
    sql = compile_filters({"document_id": "doc-1", "file_name": "a.md", "tags": ["finance", "q3"]})
    assert "chunks.document_id =" in sql
    assert "chunks.metadata" in sql
    assert "@>" in sql
    assert sql.count("@>") == 2


def test_none_filter_values_are_ignored():
    sql = compile_filters({"file_name": None, "document_id": "d"})
    assert "file_name" not in sql
    assert "chunks.document_id" in sql
