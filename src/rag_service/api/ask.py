"""Unified ask endpoint across vector, graph and relational sources."""

from fastapi import APIRouter, Depends

from rag_service.api.deps import get_container, get_request_id
from rag_service.api.schemas import ChatRequest
from rag_service.core.container import Container
from rag_service.core.exceptions import ServiceUnavailableError
from rag_service.core.response import success_response
from rag_service.domain.models import ChatMessage
from rag_service.retrieval.metadata import normalize_filters

router = APIRouter(prefix="/ask", tags=["ask"])


@router.post("")
async def ask(
    payload: ChatRequest,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    service = container.ask_service
    if service is None:
        raise ServiceUnavailableError("Ask service is not configured")
    history = (
        [ChatMessage(role=item.role, content=item.content) for item in payload.history] if payload.history else None
    )
    result = await service.ask(
        payload.question,
        mode=payload.mode,
        top_k=payload.top_k or container.settings.rag_top_k,
        threshold=container.settings.rag_threshold if payload.threshold is None else payload.threshold,
        filters=normalize_filters(payload.filters),
        history=history,
    )
    return success_response(result.model_dump(mode="json"), request_id=request_id)
