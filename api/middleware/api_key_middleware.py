"""Middleware enforcing X-API-Key authentication on protected API routes."""

from __future__ import annotations

import hmac

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from api.config.settings import Settings
from api.core.errors import error_response

PROTECTED_PATH_PREFIX = "/v1/"


class ApiKeyMiddleware(BaseHTTPMiddleware):
    """Protect /v1/* routes using constant-time X-API-Key verification."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        if not request.url.path.startswith(PROTECTED_PATH_PREFIX):
            return await call_next(request)

        settings: Settings = request.app.state.settings
        expected = settings.receipt_api_key

        if not expected:
            if settings.require_api_key:
                return error_response(
                    status_code=500,
                    code="API_KEY_NOT_CONFIGURED",
                    message="Server API key is not configured.",
                )
            return await call_next(request)

        provided_key = request.headers.get("X-API-Key")
        if not provided_key or not hmac.compare_digest(provided_key.strip(), expected):
            return error_response(
                status_code=401,
                code="UNAUTHORIZED",
                message="Invalid or missing X-API-Key header.",
            )

        return await call_next(request)
