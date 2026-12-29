"""Shared pytest fixtures and helpers."""

import socket
from urllib.parse import urlparse

import pytest

from rag_service.core.config import Settings
from rag_service.infrastructure.db.repository import PostgresRepository
from rag_service.infrastructure.db.session import Database


def tcp_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def postgres_available() -> bool:
    url = urlparse(Settings().database_url.replace("+asyncpg", ""))
    return tcp_open(url.hostname or "localhost", url.port or 5432)


@pytest.fixture
async def pg_repository():
    if not postgres_available():
        pytest.skip("PostgreSQL is not reachable")
    settings = Settings()
    database = Database(settings.database_url)
    repository = PostgresRepository(database)
    yield repository
    await database.dispose()
