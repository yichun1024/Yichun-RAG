import pytest
from fastapi.testclient import TestClient

from rag_service.core.config import Settings
from rag_service.core.exceptions import BadRequestError
from rag_service.generation.text2sql import (
    Text2SqlResult,
    Text2SqlService,
    format_schema,
    validate_readonly_sql,
)
from rag_service.main import create_app
from tests.fakes import ScriptedChatModel
from tests.helpers import fake_container


def test_validate_readonly_sql_accepts_select_and_with():
    assert validate_readonly_sql("SELECT name FROM staff") == "SELECT name FROM staff\nLIMIT 100"
    assert validate_readonly_sql("SELECT name FROM staff LIMIT 5") == "SELECT name FROM staff LIMIT 5"
    assert validate_readonly_sql("```sql\nWITH t AS (SELECT 1 AS x) SELECT * FROM t\n```") == (
        "WITH t AS (SELECT 1 AS x) SELECT * FROM t\nLIMIT 100"
    )
    assert validate_readonly_sql("SELECT 1 AS one;") == "SELECT 1 AS one\nLIMIT 100"
    assert validate_readonly_sql("SELECT name -- comment\nFROM staff") == "SELECT name\nFROM staff\nLIMIT 100"


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "DELETE FROM staff",
        "UPDATE staff SET name = 'x'",
        "INSERT INTO staff VALUES (1)",
        "DROP TABLE staff",
        "ALTER TABLE staff ADD COLUMN x int",
        "CREATE TABLE evil (id int)",
        "SELECT 1; DROP TABLE staff",
        "SELECT 1; SELECT 2",
        "WITH t AS (DELETE FROM staff RETURNING *) SELECT * FROM t",
        "SELECT * FROM staff FOR UPDATE",
    ],
)
def test_validate_readonly_sql_rejects_unsafe_statements(sql):
    with pytest.raises(BadRequestError):
        validate_readonly_sql(sql)


def test_format_schema_groups_columns_by_table():
    rows = [
        ("public", "staff", "id", "bigint"),
        ("public", "staff", "name", "text"),
        ("app", "dept", "id", "bigint"),
    ]
    schema = format_schema(rows)
    assert "CREATE TABLE public.staff (\n  id bigint,\n  name text\n);" in schema
    assert "CREATE TABLE app.dept (\n  id bigint\n);" in schema


async def test_generate_sql_uses_schema_and_cleans_model_output():
    chat = ScriptedChatModel(["```sql\nSELECT name FROM public.staff WHERE dept_id = 'd1'\n```"])
    service = Text2SqlService(
        chat_model=chat,
        schema_provider=_schema,
        max_rows=20,
    )
    sql = await service.generate_sql("d1 部门有哪些人")
    assert sql == "SELECT name FROM public.staff WHERE dept_id = 'd1'\nLIMIT 20"
    prompt = chat.calls[0]["messages"][0].content
    assert "CREATE TABLE public.staff" in prompt
    assert "d1 部门有哪些人" in prompt
    assert "只读" in prompt


async def _schema() -> str:
    return "CREATE TABLE public.staff (\n  name text,\n  dept_id text\n);"


async def test_generate_sql_rejects_dml_output():
    chat = ScriptedChatModel(["DELETE FROM staff WHERE dept_id = 'd1'"])
    service = Text2SqlService(chat_model=chat, schema_provider=_schema)
    with pytest.raises(BadRequestError):
        await service.generate_sql("删掉 d1 部门")


async def test_generate_sql_requires_schema():
    service = Text2SqlService(chat_model=ScriptedChatModel([]), schema_provider=_empty_schema)
    with pytest.raises(BadRequestError):
        await service.generate_sql("问题")


async def _empty_schema() -> str:
    return ""


class FakeText2SqlService:
    async def answer(self, question: str) -> Text2SqlResult:
        return Text2SqlResult(sql="SELECT 1\nLIMIT 100", columns=["?column?"], rows=[[1]])


def test_sql_query_endpoint():
    container = fake_container(Settings(), with_ingestion=False)
    container.text2sql_service = FakeText2SqlService()
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/sql/query", json={"question": "查询员工数量"})
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["columns"] == ["?column?"]
    assert data["rows"] == [[1]]
    assert data["sql"].startswith("SELECT 1")


def test_sql_query_without_service_returns_503():
    container = fake_container(Settings(), with_ingestion=False)
    container.text2sql_service = None
    with TestClient(create_app(container.settings, container=container)) as client:
        response = client.post("/api/v1/sql/query", json={"question": "查询员工数量"})
    assert response.status_code == 503
