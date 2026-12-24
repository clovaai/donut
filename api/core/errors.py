"""Typed API error definitions and FastAPI exception handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas.receipt_schema import ErrorResponse

logger = logging.getLogger("receipt_api")


class ApiError(Exception):
    """Structured error mapped to the shared JSON error contract."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: Any | None = None,
) -> JSONResponse:
    """Build a JSONResponse adhering to ErrorResponse."""
    payload = ErrorResponse(code=code, message=message, details=details).model_dump(
        exclude_none=True
    )
    return JSONResponse(status_code=status_code, content=payload)


def register_exception_handlers(app: FastAPI) -> None:
    """Register uniform exception handlers on the FastAPI app instance."""

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, ApiError):
            return error_response(exc.status_code, exc.code, exc.message, exc.details)
        return error_response(
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected error occurred.",
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: Exception) -> JSONResponse:
        details = exc.errors() if isinstance(exc, RequestValidationError) else None
        return error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            details=details,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error during request: %s", exc)
        return error_response(
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected error occurred.",
        )
