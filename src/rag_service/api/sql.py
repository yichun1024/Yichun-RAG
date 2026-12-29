"""Text2SQL endpoint."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from rag_service.api.deps import get_container, get_request_id
from rag_service.core.container import Container
from rag_service.core.exceptions import ServiceUnavailableError
from rag_service.core.response import success_response

router = APIRouter(prefix="/sql", tags=["sql"])


class SqlQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@router.post("/query")
async def sql_query(
    payload: SqlQueryRequest,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    service = container.text2sql_service
    if service is None:
        raise ServiceUnavailableError("Text2SQL service is not configured")
    result = await service.answer(payload.question)
    return success_response(result.model_dump(mode="json"), request_id=request_id)
