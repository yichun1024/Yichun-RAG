"""Health check endpoints."""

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
    settings = request.app.state.settings
    checks: dict[str, str] = {"application": "ok"}
    # Dependency checks are attached by later phases; readiness must never raise here.
    status = "ready" if all(value == "ok" for value in checks.values()) else "degraded"
    return success_response(
        {"status": status, "checks": checks, "version": settings.app_version},
        request_id=getattr(request.state, "request_id", None),
    )
