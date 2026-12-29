"""Application error hierarchy and error codes."""

from typing import Any


class ErrorCode:
    OK = 0
    BAD_REQUEST = 40000
    VALIDATION_ERROR = 42200
    UNAUTHORIZED = 40100
    FORBIDDEN = 40300
    NOT_FOUND = 40400
    CONFLICT = 40900
    PAYLOAD_TOO_LARGE = 41300
    RATE_LIMITED = 42900
    INTERNAL_ERROR = 50000
    NOT_IMPLEMENTED = 50100
    UPSTREAM_ERROR = 50200
    SERVICE_UNAVAILABLE = 50300


class AppError(Exception):
    """Base class for all expected application errors."""

    code: int = ErrorCode.INTERNAL_ERROR
    status_code: int = 500
    message: str = "Internal server error"

    def __init__(self, message: str | None = None, *, details: Any = None, code: int | None = None) -> None:
        self.message = message or self.message
        self.details = details
        if code is not None:
            self.code = code
        super().__init__(self.message)


class BadRequestError(AppError):
    code = ErrorCode.BAD_REQUEST
    status_code = 400
    message = "Bad request"


class AuthError(AppError):
    code = ErrorCode.UNAUTHORIZED
    status_code = 401
    message = "Unauthorized"


class ForbiddenError(AppError):
    code = ErrorCode.FORBIDDEN
    status_code = 403
    message = "Forbidden"


class NotFoundError(AppError):
    code = ErrorCode.NOT_FOUND
    status_code = 404
    message = "Resource not found"


class ConflictError(AppError):
    code = ErrorCode.CONFLICT
    status_code = 409
    message = "Conflict"


class PayloadTooLargeError(AppError):
    code = ErrorCode.PAYLOAD_TOO_LARGE
    status_code = 413
    message = "Payload too large"


class RateLimitError(AppError):
    code = ErrorCode.RATE_LIMITED
    status_code = 429
    message = "Too many requests"


class UpstreamError(AppError):
    code = ErrorCode.UPSTREAM_ERROR
    status_code = 502
    message = "Upstream service error"


class ServiceUnavailableError(AppError):
    code = ErrorCode.SERVICE_UNAVAILABLE
    status_code = 503
    message = "Service unavailable"


class NotImplementedAppError(AppError):
    code = ErrorCode.NOT_IMPLEMENTED
    status_code = 501
    message = "Not implemented"
