"""FastAPI dependencies."""

from fastapi import Request

from rag_service.core.container import Container


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def get_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)
