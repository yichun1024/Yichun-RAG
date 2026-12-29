"""Text2SQL with schema introspection and defense-in-depth read-only execution."""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import text

from rag_service.core.exceptions import BadRequestError, ServiceUnavailableError
from rag_service.core.logging import get_logger
from rag_service.domain.models import ChatMessage

logger = get_logger("rag_service.text2sql")

TEXT2SQL_PROMPT = """你是 PostgreSQL SQL 专家。请根据下面的表结构，把用户问题转换为一条只读的 SELECT 查询语句。
要求：
1. 只输出 SQL，不要解释，不要输出 Markdown 代码块。
2. 只能查询，不能执行修改、删除、建表等操作。
3. 只能使用给定表结构中的表和字段。
4. 如果无法根据表结构回答，输出空字符串。
5. 日期相关条件请参考今天日期：{today}

# 表结构
{tables}

# 用户问题
{question}
"""

FORBIDDEN_KEYWORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "truncate",
    "grant",
    "revoke",
    "copy",
    "call",
    "execute",
    "merge",
    "vacuum",
    "analyze",
    "begin",
    "commit",
    "rollback",
)
FORBIDDEN_RE = re.compile(r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE)
SELECT_RE = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


class Text2SqlResult(BaseModel):
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)


def _strip_comments(sql: str) -> str:
    without_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", without_block)


def validate_readonly_sql(raw_sql: str, *, max_rows: int = 100) -> str:
    """Clean model output and enforce a single read-only SELECT with a row limit."""
    sql = (raw_sql or "").strip()
    if not sql:
        raise BadRequestError("No SQL was generated for this question")
    if sql.startswith("```"):
        sql = re.sub(r"^```[a-zA-Z]*\s*", "", sql)
        sql = re.sub(r"\s*```$", "", sql)
    sql = _strip_comments(sql).strip().rstrip(";").strip()
    sql = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in sql.splitlines() if line.strip())
    if not sql:
        raise BadRequestError("No SQL was generated for this question")
    if ";" in sql:
        raise BadRequestError("Multiple SQL statements are not allowed")
    if not SELECT_RE.match(sql):
        raise BadRequestError("Only read-only SELECT statements are allowed")
    match = FORBIDDEN_RE.search(sql)
    if match:
        raise BadRequestError(f"Forbidden SQL keyword detected: {match.group(1)}")
    if not re.search(r"\blimit\b", sql, flags=re.IGNORECASE):
        sql = f"{sql}\nLIMIT {max_rows}"
    return sql


def format_schema(rows: list[tuple[str, str, str, str]]) -> str:
    """Build compact CREATE TABLE-like schema text from information_schema rows."""
    tables: dict[tuple[str, str], list[str]] = {}
    for schema, table, column, data_type in rows:
        tables.setdefault((schema, table), []).append(f"  {column} {data_type}")
    blocks = []
    for (schema, table), columns in tables.items():
        blocks.append(f"CREATE TABLE {schema}.{table} (\n" + ",\n".join(columns) + "\n);")
    return "\n\n".join(blocks)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


class Text2SqlService:
    def __init__(
        self,
        *,
        chat_model: Any,
        database: Any = None,
        schema_provider: Any = None,
        max_rows: int = 100,
        statement_timeout_ms: int = 5000,
    ) -> None:
        self.chat_model = chat_model
        self.database = database
        self.schema_provider = schema_provider
        self.max_rows = max_rows
        self.statement_timeout_ms = statement_timeout_ms
        self._schema_cache: str | None = None

    async def get_schema(self) -> str:
        if self.schema_provider is not None:
            return str(await self.schema_provider())
        if self.database is None:
            return ""
        if self._schema_cache is not None:
            return self._schema_cache
        query = text(
            """
            SELECT table_schema, table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
            ORDER BY table_schema, table_name, ordinal_position
            """
        )
        async with self.database.engine.connect() as connection:
            result = await connection.execute(query)
            rows = [(str(a), str(b), str(c), str(d)) for a, b, c, d in result.fetchall()]
        self._schema_cache = format_schema(rows)
        return self._schema_cache

    async def generate_sql(self, question: str) -> str:
        schema = await self.get_schema()
        if not schema.strip():
            raise BadRequestError("No database schema is available for text2sql")
        prompt = TEXT2SQL_PROMPT.format(today=dt.date.today().isoformat(), tables=schema, question=question.strip())
        result = await self.chat_model.chat([ChatMessage(role="user", content=prompt)], temperature=0.0)
        return validate_readonly_sql(result.content, max_rows=self.max_rows)

    async def execute(self, sql: str) -> tuple[list[str], list[list[Any]]]:
        if self.database is None:
            raise ServiceUnavailableError("SQL execution is not configured")
        async with self.database.session() as session:
            async with session.begin():
                await session.execute(text("SET TRANSACTION READ ONLY"))
                await session.execute(text(f"SET LOCAL statement_timeout = {int(self.statement_timeout_ms)}"))
                result = await session.execute(text(sql))
                columns = [str(name) for name in result.keys()]
                rows = [[_jsonable(value) for value in row] for row in result.fetchmany(self.max_rows)]
        return columns, rows

    async def answer(self, question: str) -> Text2SqlResult:
        sql = await self.generate_sql(question)
        columns, rows = await self.execute(sql)
        return Text2SqlResult(sql=sql, columns=columns, rows=rows)
