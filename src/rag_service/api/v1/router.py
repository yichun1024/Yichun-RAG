"""API v1 router aggregation."""

from fastapi import APIRouter

from rag_service.api.debug import router as debug_router

api_router = APIRouter()
api_router.include_router(debug_router)
