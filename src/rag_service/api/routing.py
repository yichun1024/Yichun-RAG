"""Query routing endpoint."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from rag_service.api.deps import get_container, get_request_id
from rag_service.core.container import Container
from rag_service.core.exceptions import ServiceUnavailableError
from rag_service.core.response import success_response

router = APIRouter(prefix="/router", tags=["router"])


class RouteRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@router.post("/route")
async def route_question(
    payload: RouteRequest,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    query_router = container.query_router
    if query_router is None:
        raise ServiceUnavailableError("Query router is not configured: set DASHSCOPE_API_KEY")
    decision = await query_router.route(payload.question)
    return success_response(
        {"question": payload.question, "route": decision.value},
        request_id=request_id,
    )
