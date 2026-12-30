"""Unified API response envelope."""

from typing import Any

from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from rag_service.core.exceptions import ErrorCode


class ApiResponse(BaseModel):
    code: int = ErrorCode.OK
    message: str = "ok"
    data: Any = None
    request_id: str | None = None

    @classmethod
    def success(cls, data: Any = None, *, message: str = "ok", request_id: str | None = None) -> "ApiResponse":
        return cls(code=ErrorCode.OK, message=message, data=data, request_id=request_id)

    @classmethod
    def failure(cls, code: int, message: str, *, data: Any = None, request_id: str | None = None) -> "ApiResponse":
        return cls(code=code, message=message, data=data, request_id=request_id)


def success_response(
    data: Any = None, *, message: str = "ok", request_id: str | None = None, status_code: int = 200
) -> JSONResponse:
    payload = ApiResponse.success(data, message=message, request_id=request_id)
    return JSONResponse(status_code=status_code, content=jsonable_encoder(payload))


def error_response(
    status_code: int, code: int, message: str, *, request_id: str | None = None, data: Any = None
) -> JSONResponse:
    payload = ApiResponse.failure(code, message, data=data, request_id=request_id)
    return JSONResponse(status_code=status_code, content=jsonable_encoder(payload))
