"""FastAPI application factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from rag_service.core.config import Settings, get_settings
from rag_service.core.logging import configure_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    configure_logging(settings.log_level, settings.log_json)
    get_logger().info("application_started", environment=settings.environment, version=settings.app_version)
    yield
    get_logger().info("application_stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
        description="Enterprise-grade RAG service: ingestion, retrieval, rerank, GraphRAG, Text2SQL and multimodal QA.",
    )
    app.state.settings = settings
    return app


app = create_app()
