"""File upload and presigned download URL endpoints."""

import re
import uuid

from fastapi import APIRouter, Depends, File, Query, UploadFile

from rag_service.api.deps import get_container, get_request_id
from rag_service.core.container import Container
from rag_service.core.exceptions import BadRequestError, PayloadTooLargeError, ServiceUnavailableError
from rag_service.core.response import success_response

router = APIRouter(prefix="/files", tags=["files"])
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+")


def _require_storage(container: Container):
    storage = container.object_storage
    if storage is None:
        raise ServiceUnavailableError("Object storage is not configured")
    return storage


@router.post("")
async def upload_file(
    file: UploadFile = File(...),
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    storage = _require_storage(container)
    data = await file.read()
    if not data:
        raise BadRequestError("Empty file")
    limit = container.settings.max_upload_mb * 1024 * 1024
    if len(data) > limit:
        raise PayloadTooLargeError(f"File exceeds {container.settings.max_upload_mb} MB limit")
    raw_name = (file.filename or "file.bin").replace("\\", "/").rsplit("/", 1)[-1]
    safe_name = _SAFE_NAME.sub("_", raw_name) or "file.bin"
    object_name = f"{uuid.uuid4().hex}_{safe_name}"
    content_type = file.content_type or "application/octet-stream"
    await storage.put_object(object_name, data, content_type)
    return success_response(
        {"object_name": object_name, "file_name": raw_name, "size": len(data), "content_type": content_type},
        request_id=request_id,
    )


@router.get("/{object_name:path}/download-url")
async def download_url(
    object_name: str,
    expires: int = Query(default=3600, ge=60, le=7 * 24 * 3600),
    container: Container = Depends(get_container),
    request_id: str | None = Depends(get_request_id),
):
    storage = _require_storage(container)
    if not object_name or object_name.startswith("/") or ".." in object_name.split("/"):
        raise BadRequestError("Invalid object name")
    url = await storage.presigned_url(object_name, expires_seconds=expires)
    return success_response(
        {"object_name": object_name, "url": url, "expires_seconds": expires},
        request_id=request_id,
    )
