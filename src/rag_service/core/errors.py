"""Global exception handlers that always return the unified envelope."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_service.core.exceptions import AppError, ErrorCode
from rag_service.core.logging import get_logger
from rag_service.core.response import error_response

logger = get_logger("rag_service.errors")


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError):
        logger.warning("app_error", code=exc.code, message=exc.message, path=request.url.path)
        return error_response(
            exc.status_code,
            exc.code,
            exc.message,
            request_id=_request_id(request),
            data=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(request: Request, exc: RequestValidationError):
        return error_response(
            422,
            ErrorCode.VALIDATION_ERROR,
            "Request validation failed",
            request_id=_request_id(request),
            data=exc.errors(),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(request: Request, exc: StarletteHTTPException):
        code = 40000 + exc.status_code
        return error_response(
            exc.status_code,
            code,
            str(exc.detail),
            request_id=_request_id(request),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception):
        logger.exception("unhandled_error", path=request.url.path)
        debug = getattr(request.app.state.settings, "debug", False)
        return error_response(
            500,
            ErrorCode.INTERNAL_ERROR,
            "Internal server error",
            request_id=_request_id(request),
            data={"error": str(exc)} if debug else None,
        )
