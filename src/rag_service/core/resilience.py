"""Circuit breaker for external dependencies."""

from __future__ import annotations

import time
from collections.abc import Callable

from rag_service.core.logging import get_logger

logger = get_logger("rag_service.resilience")


class CircuitBreaker:
    """Simple failure-count circuit breaker.

    closed -> open after ``failure_threshold`` consecutive failures.
    open -> half_open after ``recovery_timeout`` seconds; one trial request is allowed.
    """

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout = recovery_timeout
        self.clock = clock
        self.state = "closed"
        self.failures = 0
        self.opened_at: float | None = None

    def allow_request(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            if self.opened_at is not None and self.clock() - self.opened_at >= self.recovery_timeout:
                self.state = "half_open"
                return True
            return False
        return True

    def record_success(self) -> None:
        if self.state != "closed":
            logger.info("circuit_breaker_closed", breaker=self.name)
        self.state = "closed"
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            if self.state != "open":
                logger.warning("circuit_breaker_opened", breaker=self.name, failures=self.failures)
            self.state = "open"
            self.opened_at = self.clock()
