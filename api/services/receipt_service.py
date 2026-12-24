"""Application service orchestrating model inference and receipt normalization."""

from __future__ import annotations

import logging
import time

import anyio

from api.config.settings import Settings
from api.core.errors import ApiError
from api.repositories.donut_model_repository import DonutModelRepository, InvalidImageError
from api.schemas.receipt_schema import HealthResponse, ParseReceiptResponse
from api.services.receipt_parser import normalize_cord_prediction

logger = logging.getLogger("receipt_api")


class ReceiptService:
    """Business logic for receipt scanning and service health reporting."""

    def __init__(
        self,
        settings: Settings,
        model_repository: DonutModelRepository,
    ) -> None:
        self._settings = settings
        self._model_repository = model_repository

    def get_health(self) -> HealthResponse:
        is_loaded = self._model_repository.loaded
        return HealthResponse(
            status="ok" if is_loaded else "loading",
            model=self._settings.model_id,
            modelLoaded=is_loaded,
            device=self._model_repository.device,
        )

    async def parse_receipt_bytes(self, image_bytes: bytes) -> ParseReceiptResponse:
        if not self._model_repository.loaded:
            raise ApiError(
                status_code=503,
                code="MODEL_NOT_READY",
                message="Receipt parsing model is still loading. Please retry shortly.",
            )

        try:
            image = self._model_repository.preprocess_image(image_bytes)
        except InvalidImageError as exc:
            raise ApiError(
                status_code=400,
                code="INVALID_IMAGE",
                message=str(exc),
            ) from exc

        start = time.perf_counter()
        try:
            raw_prediction = await anyio.to_thread.run_sync(self._model_repository.predict, image)
        except ApiError:
            raise
        except Exception as exc:
            logger.exception("Model inference failed: %s", exc)
            raise ApiError(
                status_code=500,
                code="INFERENCE_FAILED",
                message="Failed to run receipt extraction model.",
            ) from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000)
        parsed = normalize_cord_prediction(raw_prediction)

        return ParseReceiptResponse(
            model=self._settings.model_id,
            processingTimeMs=elapsed_ms,
            parsed=parsed,
            rawPrediction=raw_prediction if isinstance(raw_prediction, dict) else {},
        )
