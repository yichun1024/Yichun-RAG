"""Health check endpoints."""

import asyncio
import time

from fastapi import APIRouter, Request

from rag_service.core.response import success_response

router = APIRouter(tags=["health"])


@router.get("/health/live")
async def live(request: Request):
    settings = request.app.state.settings
    uptime = round(time.time() - getattr(request.app.state, "started_at", time.time()), 2)
    return success_response(
        {
            "status": "alive",
            "service": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
            "uptime_seconds": uptime,
        },
        request_id=getattr(request.state, "request_id", None),
    )


@router.get("/health/ready")
async def ready(request: Request):
    """Readiness probe: verify backing dependencies respond within a short timeout.

    Returns HTTP 503 with ``status=degraded`` when any dependency is unavailable
    so orchestrators stop routing traffic to this instance.
    """
    settings = request.app.state.settings
    checks: dict[str, str] = {"application": "ok"}
    container = getattr(request.app.state, "container", None)
    database = getattr(container, "database", None)
    if database is not None and hasattr(database, "ping"):
        try:
            await asyncio.wait_for(database.ping(), timeout=settings.health_timeout_seconds)
            checks["database"] = "ok"
        except Exception:
            checks["database"] = "unavailable"
    healthy = all(value == "ok" for value in checks.values())
    payload = {"status": "ready" if healthy else "degraded", "checks": checks, "version": settings.app_version}
    return success_response(
        payload,
        message="ok" if healthy else "Service dependencies are not ready",
        request_id=getattr(request.state, "request_id", None),
        status_code=200 if healthy else 503,
    )
