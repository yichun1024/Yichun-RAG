"""Document management endpoints."""

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from rag_service.api.deps import get_container, get_request_id
from rag_service.core.container import Container
from rag_service.core.exceptions import AppError, BadRequestError, ErrorCode, NotFoundError
from rag_service.core.logging import get_logger
from rag_service.core.response import success_response
from rag_service.core.uploads import validate_document_upload

router = APIRouter(prefix="/documents", tags=["documents"])
logger = get_logger("rag_service.documents")


@router.post("")
async def upload_document(
    file: UploadFile = File(...),
    splitter: str | None = Form(None),
    chunk_size: int | None = Form(None),
    chunk_overlap: int | None = Form(None),
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    ingestion = container.require_ingestion()
    data = await file.read()
    file_name = file.filename or "upload.bin"
    validate_document_upload(data, file_name, max_mb=container.settings.max_upload_mb)
    result = await ingestion.ingest_bytes(
        data,
        file_name,
        source_type="upload",
        splitter=splitter,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    message = "Document already exists" if result.skipped else "Document ingested"
    return success_response(result.model_dump(mode="json"), message=message, request_id=request_id)


@router.post("/batch")
async def upload_documents_batch(
    files: list[UploadFile] = File(...),
    splitter: str | None = Form(None),
    chunk_size: int | None = Form(None),
    chunk_overlap: int | None = Form(None),
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    """Ingest several files in one request; each file succeeds or fails independently."""
    ingestion = container.require_ingestion()
    settings = container.settings
    if len(files) > settings.max_batch_files:
        raise BadRequestError(
            f"Too many files in one batch: limit is {settings.max_batch_files}",
            details={"received": len(files), "limit": settings.max_batch_files},
        )
    items: list[dict] = []
    succeeded = 0
    for upload in files:
        file_name = upload.filename or "upload.bin"
        try:
            data = await upload.read()
            validate_document_upload(data, file_name, max_mb=settings.max_upload_mb)
            result = await ingestion.ingest_bytes(
                data,
                file_name,
                source_type="upload",
                splitter=splitter,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            items.append(
                {
                    "file_name": file_name,
                    "ok": True,
                    "document_id": result.document_id,
                    "status": result.status.value,
                    "chunk_count": result.chunk_count,
                    "skipped": result.skipped,
                }
            )
            succeeded += 1
        except AppError as exc:
            items.append({"file_name": file_name, "ok": False, "error": exc.message, "code": exc.code})
        except Exception as exc:
            logger.exception("batch_ingest_failed", file_name=file_name)
            items.append(
                {
                    "file_name": file_name,
                    "ok": False,
                    "error": str(exc)[:200] or "Ingestion failed",
                    "code": ErrorCode.INTERNAL_ERROR,
                }
            )
        finally:
            await upload.close()
    payload = {
        "total": len(files),
        "succeeded": succeeded,
        "failed": len(files) - succeeded,
        "items": items,
    }
    return success_response(payload, message="Batch ingestion completed", request_id=request_id)


@router.get("")
async def list_documents(
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    repository = container.repository
    documents = await repository.list_documents(offset=offset, limit=limit)
    total = await repository.count_documents()
    payload = {
        "items": [document.model_dump(mode="json") for document in documents],
        "total": total,
        "offset": offset,
        "limit": limit,
    }
    return success_response(payload, request_id=request_id)


@router.get("/{document_id}")
async def get_document(
    document_id: str,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    repository = container.repository
    document = await repository.get(document_id)
    if document is None:
        raise NotFoundError("Document not found")
    chunks = await repository.get_chunks(document_id, limit=100)
    payload = {
        "document": document.model_dump(mode="json"),
        "chunks": [
            {
                "id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ],
    }
    return success_response(payload, request_id=request_id)


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    repository = container.repository
    document = await repository.get(document_id)
    if document is None:
        raise NotFoundError("Document not found")
    if container.ingestion is not None:
        deleted = await container.ingestion.delete_document(document_id)
    else:
        await repository.delete_document(document_id)
        deleted = await repository.delete(document_id)
    return success_response({"deleted": bool(deleted), "document_id": document_id}, request_id=request_id)
