"""Controller for health and readiness endpoints."""

from __future__ import annotations

from fastapi.responses import JSONResponse

from api.services.receipt_service import ReceiptService


class HealthController:
    """Handles HTTP response formatting for health probes."""

    def __init__(self, receipt_service: ReceiptService) -> None:
        self._receipt_service = receipt_service

    def get_health(self) -> JSONResponse:
        body = self._receipt_service.get_health()
        return JSONResponse(
            status_code=200 if body.modelLoaded else 503,
            content=body.model_dump(),
        )
