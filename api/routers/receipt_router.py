"""Router definitions for receipt parsing endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Request, UploadFile

from api.controllers.receipt_controller import ReceiptController
from api.schemas.receipt_schema import ParseReceiptResponse

router = APIRouter(prefix="/v1/receipts", tags=["receipts"])


@router.post("/parse", response_model=ParseReceiptResponse)
async def parse_receipt(
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> ParseReceiptResponse:
    """Extract structured line items and totals from an uploaded receipt image."""
    controller: ReceiptController = request.app.state.receipt_controller
    return await controller.parse_receipt(file)
