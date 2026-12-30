"""Answer feedback endpoints: capture user ratings and expose aggregate quality stats."""

import uuid
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from rag_service.api.deps import get_container, get_request_id
from rag_service.core.container import Container
from rag_service.core.exceptions import BadRequestError
from rag_service.core.guard import sanitize_question
from rag_service.core.response import success_response
from rag_service.domain.models import FeedbackRecord

router = APIRouter(prefix="/feedback", tags=["feedback"])


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=20000)
    rating: Literal["up", "down"]
    mode: str = Field(default="naive", max_length=32)
    comment: str = Field(default="", max_length=2000)
    sources: list[str] = Field(default_factory=list, max_length=50)


@router.post("")
async def submit_feedback(
    payload: FeedbackRequest,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    question = sanitize_question(payload.question)
    answer = payload.answer.strip()
    if not question:
        raise BadRequestError("Question is empty after sanitization")
    if not answer:
        raise BadRequestError("Answer must not be blank")
    record = FeedbackRecord(
        id=uuid.uuid4().hex,
        question=question,
        answer=answer[:20000],
        rating=payload.rating,
        mode=payload.mode,
        comment=sanitize_question(payload.comment, max_length=2000),
        source_ids=[str(item).strip() for item in payload.sources if str(item).strip()][:50],
    )
    saved = await container.require_repository().add_feedback(record)
    return success_response(saved.model_dump(mode="json"), message="Feedback recorded", request_id=request_id)


@router.get("/stats")
async def feedback_stats(
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    stats = await container.require_repository().feedback_stats()
    return success_response(stats.model_dump(mode="json"), request_id=request_id)
