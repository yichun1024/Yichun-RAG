"""GraphRAG endpoints."""

from fastapi import APIRouter, Depends, Query

from rag_service.api.deps import get_container, get_request_id
from rag_service.core.container import Container
from rag_service.core.exceptions import ServiceUnavailableError
from rag_service.core.response import success_response

router = APIRouter(prefix="/graph", tags=["graph"])


@router.post("/init")
async def init_graph(
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    if container.graph_store is None:
        raise ServiceUnavailableError("Neo4j graph store is not configured")
    summary = await container.graph_store.load_demo()
    return success_response({"loaded": summary}, request_id=request_id)


@router.get("/ask")
async def ask_graph(
    movie_name: str = Query(min_length=1, max_length=200),
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    service = container.graph_rag_service
    if service is None:
        raise ServiceUnavailableError("GraphRAG service is not configured")
    result = await service.ask(movie_name)
    return success_response(result.model_dump(mode="json"), request_id=request_id)
