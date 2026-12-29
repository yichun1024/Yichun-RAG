"""Debug endpoints for inspecting parsing, cleaning and splitting. Disabled by default."""

from fastapi import APIRouter, File, Form, Request, UploadFile

from rag_service.core.exceptions import BadRequestError, NotFoundError
from rag_service.core.response import success_response
from rag_service.domain.models import ChunkDraft
from rag_service.ingestion.cleaner import DocumentCleaner
from rag_service.ingestion.readers import default_registry
from rag_service.ingestion.splitters import build_splitter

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


@router.post("/split")
async def split_file(
    request: Request,
    file: UploadFile = File(...),
    strategy: str = Form("overlap"),
    chunk_size: int = Form(500),
    overlap: int = Form(50),
):
    _require_debug(request)
    data = await file.read()
    file_name = file.filename or "unknown.txt"
    if chunk_size <= 0:
        raise BadRequestError("chunk_size must be positive")
    splitter = build_splitter(strategy, chunk_size=chunk_size, overlap=overlap)
    parsed = default_registry().read(data, file_name)
    cleaned = DocumentCleaner.clean_documents(parsed)
    drafts: list[ChunkDraft] = []
    for document in cleaned:
        for draft in splitter.split(document.text, document.metadata):
            draft.index = len(drafts)
            drafts.append(draft)
    payload = {
        "file_name": file_name,
        "strategy": strategy,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunk_count": len(drafts),
        "chunks": [{"index": draft.index, "text": draft.text, "metadata": draft.metadata} for draft in drafts],
    }
    return success_response(payload, request_id=getattr(request.state, "request_id", None))
