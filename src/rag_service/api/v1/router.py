"""API v1 router aggregation."""

from fastapi import APIRouter

from rag_service.api.ask import router as ask_router
from rag_service.api.chat import router as chat_router
from rag_service.api.debug import router as debug_router
from rag_service.api.documents import router as documents_router
from rag_service.api.feedback import router as feedback_router
from rag_service.api.files import router as files_router
from rag_service.api.graph import router as graph_router
from rag_service.api.jobs import router as jobs_router
from rag_service.api.metadata import router as metadata_router
from rag_service.api.retrieval import router as retrieval_router
from rag_service.api.routing import router as routing_router
from rag_service.api.sql import router as sql_router

api_router = APIRouter()
api_router.include_router(debug_router)
api_router.include_router(documents_router)
api_router.include_router(retrieval_router)
api_router.include_router(chat_router)
api_router.include_router(routing_router)
api_router.include_router(metadata_router)
api_router.include_router(graph_router)
api_router.include_router(sql_router)
api_router.include_router(ask_router)
api_router.include_router(files_router)
api_router.include_router(jobs_router)
api_router.include_router(feedback_router)
