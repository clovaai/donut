"""Controller for receipt parsing endpoints."""

from __future__ import annotations

from fastapi import UploadFile

from api.config.settings import Settings
from api.core.errors import ApiError
from api.schemas.receipt_schema import ParseReceiptResponse
from api.services.receipt_service import ReceiptService


class ReceiptController:
    """Validates HTTP upload constraints and delegates parsing to ReceiptService."""

    def __init__(self, settings: Settings, receipt_service: ReceiptService) -> None:
        self._settings = settings
        self._receipt_service = receipt_service

    async def parse_receipt(self, file: UploadFile) -> ParseReceiptResponse:
        content_type = (file.content_type or "").split(";")[0].strip().lower()
        if content_type not in self._settings.allowed_mime_types:
            raise ApiError(
                status_code=400,
                code="INVALID_FILE_TYPE",
                message=(
                    f"Unsupported image content type '{content_type or 'unknown'}'. "
                    "Allowed types: image/jpeg, image/png, image/webp."
                ),
            )

        image_bytes = await file.read()
        if not image_bytes:
            raise ApiError(
                status_code=400,
                code="INVALID_IMAGE",
                message="Uploaded image file is empty.",
            )

        if len(image_bytes) > self._settings.max_file_size_bytes:
            raise ApiError(
                status_code=413,
                code="FILE_TOO_LARGE",
                message=(
                    f"Image exceeds maximum allowed size of "
                    f"{self._settings.max_file_size_bytes} bytes."
                ),
            )

        return await self._receipt_service.parse_receipt_bytes(image_bytes)
