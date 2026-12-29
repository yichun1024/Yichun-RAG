"""Neo4j graph store adapter with parameterized Cypher queries."""

from __future__ import annotations

from typing import Any

from neo4j import AsyncGraphDatabase

from rag_service.core.logging import get_logger

logger = get_logger("rag_service.graph")

DEMO_MOVIES: list[dict[str, Any]] = [
    {"title": "十面埋伏", "year": 2004, "director": "张艺谋"},
    {"title": "影", "year": 2018, "director": "张艺谋"},
    {"title": "英雄", "year": 2002, "director": "张艺谋"},
    {"title": "误杀", "year": 2019, "director": "陈思诚"},
    {"title": "唐人街探案", "year": 2015, "director": "陈思诚"},
]

CONTEXT_QUERY = """
MATCH (d:Director)-[:DIRECTED]->(m:Movie {title: $title})
OPTIONAL MATCH (d)-[:DIRECTED]->(other:Movie)
RETURN d.name AS director, m.title AS movie, m.year AS year,
       collect(DISTINCT other.title) AS filmography
LIMIT 1
"""

CONTEXT_BY_QUESTION_QUERY = """
MATCH (m:Movie)
WHERE $question CONTAINS m.title
MATCH (d:Director)-[:DIRECTED]->(m)
OPTIONAL MATCH (d)-[:DIRECTED]->(other:Movie)
RETURN d.name AS director, m.title AS movie, m.year AS year,
       collect(DISTINCT other.title) AS filmography
LIMIT 1
"""


def format_movie_context(movie: str, year: int | None, director: str, filmography: list[str]) -> str:
    year_text = f"（{year}）" if year else ""
    others = [title for title in filmography if title and title != movie]
    if not others:
        return f"电影《{movie}》{year_text}的导演是{director}。"
    return f"电影《{movie}》{year_text}的导演是{director}，他还执导过：{'、'.join(others)}。"


class Neo4jGraphStore:
    def __init__(
        self,
        *,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
        driver: Any | None = None,
    ) -> None:
        self.database = database
        self._driver = driver or AsyncGraphDatabase.driver(uri, auth=(user, password))
        self._owns_driver = driver is None

    async def close(self) -> None:
        if self._owns_driver:
            await self._driver.close()

    async def init_schema(self) -> None:
        statements = [
            "CREATE CONSTRAINT movie_title IF NOT EXISTS FOR (m:Movie) REQUIRE m.title IS UNIQUE",
            "CREATE CONSTRAINT director_name IF NOT EXISTS FOR (d:Director) REQUIRE d.name IS UNIQUE",
        ]
        async with self._driver.session(database=self.database) as session:
            for statement in statements:
                result = await session.run(statement)
                await result.consume()

    async def load_demo(self) -> dict[str, int]:
        await self.init_schema()
        cypher = """
        UNWIND $rows AS row
        MERGE (d:Director {name: row.director})
        MERGE (m:Movie {title: row.title})
        SET m.year = row.year
        MERGE (d)-[:DIRECTED]->(m)
        """
        async with self._driver.session(database=self.database) as session:
            result = await session.run(cypher, rows=DEMO_MOVIES)
            await result.consume()
        return {
            "movies": len(DEMO_MOVIES),
            "directors": len({row["director"] for row in DEMO_MOVIES}),
        }

    @staticmethod
    def _render_context(record: Any, fallback_movie: str) -> str:
        if not record:
            return ""
        data = dict(record)
        filmography = list(data.get("filmography") or [])
        return format_movie_context(
            str(data.get("movie") or fallback_movie),
            data.get("year"),
            str(data.get("director") or ""),
            [str(title) for title in filmography],
        )

    async def get_director_movies_context(self, movie_name: str) -> str:
        if not movie_name or not movie_name.strip():
            return ""
        async with self._driver.session(database=self.database) as session:
            result = await session.run(CONTEXT_QUERY, title=movie_name.strip())
            record = await result.single()
        return self._render_context(record, movie_name.strip())

    async def get_context_for_question(self, question: str) -> str:
        """Find a movie mentioned in a natural-language question and return directorial context."""
        if not question or not question.strip():
            return ""
        async with self._driver.session(database=self.database) as session:
            result = await session.run(CONTEXT_BY_QUESTION_QUERY, question=question.strip())
            record = await result.single()
        return self._render_context(record, question.strip())

    async def count_movies(self) -> int:
        async with self._driver.session(database=self.database) as session:
            result = await session.run("MATCH (m:Movie) RETURN count(m) AS count")
            record = await result.single()
        return int(dict(record).get("count", 0)) if record else 0
