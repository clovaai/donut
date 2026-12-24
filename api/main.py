"""FastAPI application factory for the My Finance Donut receipt parsing service."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI

from api.config.settings import Settings, load_settings
from api.controllers.health_controller import HealthController
from api.controllers.receipt_controller import ReceiptController
from api.core.errors import register_exception_handlers
from api.middleware.api_key_middleware import ApiKeyMiddleware
from api.repositories.donut_model_repository import DonutModelRepository
from api.routers.health_router import router as health_router
from api.routers.receipt_router import router as receipt_router
from api.services.receipt_service import ReceiptService

logger = logging.getLogger("receipt_api")


def create_app(
    settings: Settings | None = None,
    model_repository: DonutModelRepository | None = None,
) -> FastAPI:
    """Create and wire the layered FastAPI application."""
    app_settings = settings or load_settings()
    repository = model_repository or DonutModelRepository(
        model_id=app_settings.model_id,
        max_image_side=app_settings.max_image_side,
    )
    receipt_service = ReceiptService(
        settings=app_settings,
        model_repository=repository,
    )
    health_controller = HealthController(receipt_service=receipt_service)
    receipt_controller = ReceiptController(
        settings=app_settings,
        receipt_service=receipt_service,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        if app_settings.load_model_on_startup and not repository.loaded:
            logger.info("Loading Donut model: %s", app_settings.model_id)
            try:
                await anyio.to_thread.run_sync(repository.load)
                logger.info("Model loaded on device: %s", repository.device)
            except Exception:
                logger.exception("Failed to load model during startup")
        yield

    app = FastAPI(
        title="My Finance Receipt Parser API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.model_repository = repository
    app.state.receipt_service = receipt_service
    app.state.health_controller = health_controller
    app.state.receipt_controller = receipt_controller

    app.add_middleware(ApiKeyMiddleware)
    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(receipt_router)

    return app


app = create_app()
