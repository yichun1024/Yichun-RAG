"""FastAPI application factory."""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from rag_service.api import health
from rag_service.api.v1.router import api_router
from rag_service.core.config import Settings, get_settings
from rag_service.core.container import Container, build_container
from rag_service.core.errors import register_exception_handlers
from rag_service.core.logging import configure_logging, get_logger
from rag_service.core.middleware import RequestContextMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    app.state.started_at = time.time()
    configure_logging(settings.log_level, settings.log_json)
    get_logger().info("application_started", environment=settings.environment, version=settings.app_version)
    yield
    container: Container | None = getattr(app.state, "container", None)
    if container is not None:
        await container.close()
    get_logger().info("application_stopped")


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
        description="Enterprise-grade RAG service: ingestion, retrieval, rerank, GraphRAG, Text2SQL and multimodal QA.",
    )
    app.state.settings = settings
    app.state.container = container or build_container(settings)
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/", include_in_schema=False)
    async def index(request: Request):
        from rag_service.core.response import success_response

        return success_response(
            {"service": settings.app_name, "version": settings.app_version, "docs": "/docs"},
            request_id=getattr(request.state, "request_id", None),
        )

    return app


app = create_app()
