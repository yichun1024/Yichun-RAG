"""Retrieval endpoint."""

from typing import Any

from fastapi import APIRouter, Depends, Request

from rag_service.api.deps import get_container, get_request_id
from rag_service.api.schemas import RetrievalRequest
from rag_service.core.container import Container
from rag_service.core.exceptions import ServiceUnavailableError
from rag_service.core.response import success_response
from rag_service.retrieval.diversity import diversify
from rag_service.retrieval.keyword import KeywordRetriever
from rag_service.retrieval.metadata import normalize_filters
from rag_service.retrieval.rerank import RerankRetriever

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


@router.post("/search")
async def search(
    payload: RetrievalRequest,
    request: Request,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    settings = container.settings
    retriever: Any
    if payload.mode == "keyword":
        if container.keyword_store is None:
            raise ServiceUnavailableError("Keyword retrieval is not enabled; set KEYWORD_ENABLED=true")
        retriever = KeywordRetriever(container.keyword_store)
    elif payload.mode == "hybrid":
        if container.hybrid_retriever is None:
            raise ServiceUnavailableError("Hybrid retrieval requires KEYWORD_ENABLED=true and Elasticsearch")
        retriever = container.hybrid_retriever
    else:
        retriever = container.require_retriever()
    top_k = payload.top_k or settings.rag_top_k
    threshold = settings.rag_threshold if payload.threshold is None else payload.threshold
    fetch_k = max(top_k * 4, top_k) if payload.diversity > 0 else top_k
    if payload.rerank:
        retriever = RerankRetriever(
            base_retriever=retriever,
            reranker=container.require_llm(),
            top_k=fetch_k,
            candidate_k=max(settings.rag_candidate_k, fetch_k),
            enabled=True,
        )
    filters = normalize_filters(payload.filters)
    hits = await retriever.retrieve(
        payload.query,
        top_k=fetch_k,
        threshold=threshold,
        filters=filters,
    )
    if payload.diversity > 0:
        hits = diversify(hits, top_k=top_k, diversity=payload.diversity)
    metrics = getattr(request.app.state, "metrics", None)
    if metrics is not None:
        metrics.record_retrieval(payload.mode, len(hits))
    data = {
        "query": payload.query,
        "mode": payload.mode,
        "rerank": payload.rerank,
        "diversity": payload.diversity,
        "top_k": top_k,
        "threshold": threshold,
        "count": len(hits),
        "hits": [hit.model_dump(mode="json") for hit in hits],
    }
    return success_response(data, request_id=request_id)
