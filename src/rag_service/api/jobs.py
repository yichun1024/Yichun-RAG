"""Asynchronous ingestion job endpoints."""

from fastapi import APIRouter, Depends, File, Form, UploadFile

from rag_service.api.deps import get_container, get_request_id
from rag_service.core.container import Container
from rag_service.core.exceptions import NotFoundError, ServiceUnavailableError
from rag_service.core.response import success_response
from rag_service.core.uploads import validate_document_upload

router = APIRouter(tags=["jobs"])


@router.post("/documents/ingest-jobs")
async def create_ingest_job(
    file: UploadFile = File(...),
    splitter: str | None = Form(None),
    chunk_size: int | None = Form(None),
    chunk_overlap: int | None = Form(None),
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    job_manager = container.job_manager
    if job_manager is None:
        raise ServiceUnavailableError("Job manager is not configured: set DASHSCOPE_API_KEY")
    data = await file.read()
    file_name = file.filename or "upload.bin"
    validate_document_upload(data, file_name, max_mb=container.settings.max_upload_mb)
    record = await job_manager.submit_ingest(
        data,
        file_name,
        splitter=splitter,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return success_response(record.model_dump(mode="json"), message="Job accepted", request_id=request_id)


@router.get("/jobs/{job_id}")
async def get_job(
    job_id: str,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    if container.job_manager is None:
        raise ServiceUnavailableError("Job manager is not configured")
    record = await container.job_manager.get(job_id)
    if record is None:
        raise NotFoundError("Job not found")
    return success_response(record.model_dump(mode="json"), request_id=request_id)
