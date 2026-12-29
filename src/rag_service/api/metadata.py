"""Metadata-aware retrieval endpoint."""

from fastapi import APIRouter, Depends, Query

from rag_service.api.deps import get_container, get_request_id
from rag_service.core.container import Container
from rag_service.core.response import success_response
from rag_service.retrieval.metadata import build_metadata_filters

router = APIRouter(prefix="/metadata", tags=["metadata"])


@router.get("/retrieve")
async def retrieve_by_metadata(
    query: str = Query(min_length=1, max_length=4000),
    file_name: str | None = Query(default=None),
    doc_type: str | None = Query(default=None),
    tags: str | None = Query(default=None, description="Comma separated tags"),
    top_k: int = Query(default=5, ge=1, le=50),
    threshold: float | None = Query(default=None, ge=0.0, le=1.0),
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    retriever = container.require_retriever()
    settings = container.settings
    tag_list = [tag.strip() for tag in tags.split(",") if tag.strip()] if tags else None
    filters = build_metadata_filters(file_name=file_name, doc_type=doc_type, tags=tag_list)
    resolved_threshold = settings.rag_threshold if threshold is None else threshold
    hits = await retriever.retrieve(query, top_k=top_k, threshold=resolved_threshold, filters=filters)
    return success_response(
        {
            "query": query,
            "filters": filters,
            "count": len(hits),
            "hits": [hit.model_dump(mode="json") for hit in hits],
        },
        request_id=request_id,
    )
