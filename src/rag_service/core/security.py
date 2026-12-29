"""API key authentication and in-memory rate limiting."""

from __future__ import annotations

import secrets
import time
from collections import deque

from fastapi import Request

from rag_service.core.exceptions import AuthError, RateLimitError
from rag_service.core.logging import get_logger

logger = get_logger("rag_service.security")


class InMemoryRateLimiter:
    def __init__(self, limit_per_minute: int = 120, window_seconds: float = 60.0) -> None:
        self.limit = limit_per_minute
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window
        bucket = self._hits.setdefault(key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.limit:
            return False
        bucket.append(now)
        if len(self._hits) > 10000:
            self._prune(cutoff)
        return True

    def _prune(self, cutoff: float) -> None:
        stale = [key for key, bucket in self._hits.items() if not bucket or bucket[-1] <= cutoff]
        for key in stale:
            del self._hits[key]


def _provided_api_key(request: Request) -> str | None:
    header_key = request.headers.get("X-API-Key")
    if header_key:
        return header_key.strip()
    authorization = request.headers.get("Authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


async def verify_api_key(request: Request) -> None:
    settings = request.app.state.settings
    configured = settings.api_key_list
    if not configured:
        return
    provided = _provided_api_key(request)
    if not provided:
        raise AuthError("Missing API key")
    valid = any(secrets.compare_digest(provided, key) for key in configured)
    if not valid:
        raise AuthError("Invalid API key")


def _client_key(request: Request) -> str:
    provided = _provided_api_key(request)
    if provided:
        return f"key:{provided[:12]}"
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return f"ip:{forwarded.split(',')[0].strip()}"
    return f"ip:{request.client.host if request.client else 'unknown'}"


async def enforce_rate_limit(request: Request) -> None:
    limiter: InMemoryRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    if not limiter.allow(_client_key(request)):
        raise RateLimitError(f"Rate limit exceeded: {limiter.limit} requests per minute")
