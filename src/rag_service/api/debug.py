"""Debug endpoints for inspecting parsing and cleaning. Disabled by default."""

from fastapi import APIRouter, File, Request, UploadFile

from rag_service.core.exceptions import NotFoundError
from rag_service.core.response import success_response
from rag_service.ingestion.cleaner import DocumentCleaner
from rag_service.ingestion.readers import default_registry

router = APIRouter(prefix="/debug", tags=["debug"])


def _require_debug(request: Request) -> None:
    if not request.app.state.settings.debug_endpoints:
        raise NotFoundError("Not found")


@router.post("/parse")
async def parse_file(request: Request, file: UploadFile = File(...)):
    _require_debug(request)
    data = await file.read()
    file_name = file.filename or "unknown.txt"
    documents = default_registry().read(data, file_name)
    payload = {
        "file_name": file_name,
        "document_count": len(documents),
        "char_count": sum(len(document.text) for document in documents),
        "documents": [
            {"text": document.text, "metadata": document.metadata, "char_count": len(document.text)}
            for document in documents
        ],
    }
    return success_response(payload, request_id=getattr(request.state, "request_id", None))


@router.post("/clean")
async def clean_file(request: Request, file: UploadFile = File(...)):
    _require_debug(request)
    data = await file.read()
    file_name = file.filename or "unknown.txt"
    parsed = default_registry().read(data, file_name)
    cleaned = DocumentCleaner.clean_documents(parsed)
    payload = {
        "file_name": file_name,
        "document_count": len(cleaned),
        "before_chars": sum(len(document.text) for document in parsed),
        "after_chars": sum(len(document.text) for document in cleaned),
        "documents": [{"text": document.text, "metadata": document.metadata} for document in cleaned],
    }
    return success_response(payload, request_id=getattr(request.state, "request_id", None))
