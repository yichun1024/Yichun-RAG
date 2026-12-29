"""Cache adapters (Redis for production, in-memory for tests/local fallback)."""

from __future__ import annotations

from typing import Any

import redis.asyncio as aioredis


class RedisCache:
    def __init__(
        self,
        *,
        url: str = "redis://localhost:6379/0",
        client: Any | None = None,
        prefix: str = "rag:cache:",
        version_prefix: str = "rag:version:",
        default_ttl: int = 3600,
    ) -> None:
        self.redis = client or aioredis.from_url(url, decode_responses=True)
        self._owns_client = client is None
        self.prefix = prefix
        self.version_prefix = version_prefix
        self.default_ttl = default_ttl

    async def get(self, key: str) -> str | None:
        value = await self.redis.get(f"{self.prefix}{key}")
        return str(value) if value is not None else None

    async def set(self, key: str, value: str, *, ttl: int | None = None) -> None:
        await self.redis.set(f"{self.prefix}{key}", value, ex=ttl or self.default_ttl)

    async def get_version(self, namespace: str) -> int:
        value = await self.redis.get(f"{self.version_prefix}{namespace}")
        return int(value) if value is not None else 0

    async def bump_version(self, namespace: str) -> int:
        return int(await self.redis.incr(f"{self.version_prefix}{namespace}"))

    async def close(self) -> None:
        if self._owns_client:
            await self.redis.aclose()


class InMemoryCache:
    def __init__(self, *, default_ttl: int = 3600) -> None:
        self.default_ttl = default_ttl
        self.values: dict[str, str] = {}
        self.versions: dict[str, int] = {}

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def set(self, key: str, value: str, *, ttl: int | None = None) -> None:
        self.values[key] = value

    async def get_version(self, namespace: str) -> int:
        return self.versions.get(namespace, 0)

    async def bump_version(self, namespace: str) -> int:
        self.versions[namespace] = self.versions.get(namespace, 0) + 1
        return self.versions[namespace]

    async def close(self) -> None:
        return None
