"""Pydantic v2 schemas matching the aligned My Finance receipt API contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

WarningCode = Literal["AMOUNT_MISMATCH", "MISSING_TOTAL", "NO_ITEMS_DETECTED"]
PaymentMethod = Literal["cash", "card", "emoney", "unknown"]
TotalSource = Literal["extracted", "computed_from_subtotal", "computed_from_items", "none"]


class ReceiptWarning(BaseModel):
    code: WarningCode
    message: str


class ReceiptItem(BaseModel):
    name: str
    quantity: float | None = None
    unitPrice: float | None = None
    totalPrice: float | None = None
    discount: float | None = None
    rawPrice: str | None = None


class ReceiptPayment(BaseModel):
    method: PaymentMethod = "unknown"
    paidAmount: float | None = None
    changeAmount: float | None = None


class ParsedReceipt(BaseModel):
    items: list[ReceiptItem] = Field(default_factory=list)
    subtotal: float | None = None
    tax: float | None = None
    serviceCharge: float | None = None
    discount: float | None = None
    total: float | None = None
    totalSource: TotalSource = "none"
    payment: ReceiptPayment = Field(default_factory=ReceiptPayment)
    warnings: list[ReceiptWarning] = Field(default_factory=list)


class ParseReceiptResponse(BaseModel):
    model: str
    processingTimeMs: int
    parsed: ParsedReceipt
    rawPrediction: dict[str, Any]


class HealthResponse(BaseModel):
    status: Literal["ok", "loading"]
    model: str
    modelLoaded: bool
    device: str


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: Any | None = None
