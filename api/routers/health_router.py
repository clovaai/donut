"""Router definitions for health and readiness probes."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api.controllers.health_controller import HealthController
from api.schemas.receipt_schema import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> JSONResponse:
    """Return service readiness and model loading status."""
    controller: HealthController = request.app.state.health_controller
    return controller.get_health()
