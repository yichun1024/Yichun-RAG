"""RAG chat endpoint with optional SSE streaming."""

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from rag_service.api.deps import get_container, get_request_id
from rag_service.api.schemas import ChatRequest
from rag_service.core.container import Container
from rag_service.core.response import success_response
from rag_service.domain.models import ChatMessage
from rag_service.ingestion.pipeline import estimate_tokens
from rag_service.retrieval.metadata import normalize_filters
from rag_service.retrieval.pipeline import PRESETS

router = APIRouter(prefix="/chat", tags=["chat"])


@router.get("/presets")
async def list_presets(request_id: str | None = Depends(get_request_id)):
    payload = {
        "presets": [
            {
                "name": preset.name,
                "description": preset.description,
                "rewrite": preset.rewrite or preset.rewrite_with_history,
                "multi_query": preset.multi_query,
                "step_back": preset.step_back,
                "decompose": preset.decompose,
                "hybrid": preset.hybrid,
                "multimodal": preset.multimodal,
            }
            for preset in PRESETS.values()
        ]
    }
    return success_response(payload, request_id=request_id)


@router.post("")
async def chat(
    payload: ChatRequest,
    request: Request,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    rag = container.require_rag()
    settings = container.settings
    history = (
        [ChatMessage(role=item.role, content=item.content) for item in payload.history] if payload.history else None
    )
    top_k = payload.top_k or settings.rag_top_k
    threshold = settings.rag_threshold if payload.threshold is None else payload.threshold
    filters = normalize_filters(payload.filters)

    if payload.stream:

        async def event_stream() -> AsyncIterator[str]:
            collected: list[str] = []
            source_count = 0
            async for event in rag.stream_answer(
                payload.question,
                top_k=top_k,
                threshold=threshold,
                filters=filters,
                history=history,
                mode=payload.mode,
            ):
                if event.get("type") == "token":
                    collected.append(str(event.get("content", "")))
                elif event.get("type") == "sources":
                    source_count = len(event.get("sources") or [])
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            metrics = getattr(request.app.state, "metrics", None)
            if metrics is not None:
                metrics.record_retrieval(payload.mode, source_count)
                estimated = estimate_tokens(payload.question + "".join(collected))
                metrics.record_llm_usage(payload.mode, {"total_tokens": estimated, "estimated": True})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Request-ID": request_id or ""},
        )

    result = await rag.answer(
        payload.question,
        top_k=top_k,
        threshold=threshold,
        filters=filters,
        history=history,
        mode=payload.mode,
    )
    metrics = getattr(request.app.state, "metrics", None)
    if metrics is not None:
        metrics.record_retrieval(payload.mode, len(result.sources))
        metrics.record_llm_usage(payload.mode, result.usage)
    return success_response(result.model_dump(mode="json"), request_id=request_id)
