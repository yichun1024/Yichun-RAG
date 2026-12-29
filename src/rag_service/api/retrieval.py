"""Retrieval endpoint."""

from fastapi import APIRouter, Depends

from rag_service.api.deps import get_container, get_request_id
from rag_service.api.schemas import RetrievalRequest
from rag_service.core.container import Container
from rag_service.core.response import success_response

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


@router.post("/search")
async def search(
    payload: RetrievalRequest,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    retriever = container.require_retriever()
    settings = container.settings
    top_k = payload.top_k or settings.rag_top_k
    threshold = settings.rag_threshold if payload.threshold is None else payload.threshold
    hits = await retriever.retrieve(
        payload.query,
        top_k=top_k,
        threshold=threshold,
        filters=payload.filters,
    )
    data = {
        "query": payload.query,
        "top_k": top_k,
        "threshold": threshold,
        "count": len(hits),
        "hits": [hit.model_dump(mode="json") for hit in hits],
    }
    return success_response(data, request_id=request_id)
