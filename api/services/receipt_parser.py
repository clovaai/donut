"""Normalization and numeric parsing for Donut CORD-v2 receipt predictions."""

from __future__ import annotations

import math
import re
from typing import Any

from api.schemas.receipt_schema import (
    ParsedReceipt,
    PaymentMethod,
    ReceiptItem,
    ReceiptPayment,
    ReceiptWarning,
    TotalSource,
)

_CURRENCY_PREFIX_RE = re.compile(r"(?i)\b(?:rp|idr|usd)\b\.?|[$\u20ac\u00a3]")
_NON_NUMERIC_CHARS_RE = re.compile(r"[^0-9.,\-]")
_LEADING_NUMBER_RE = re.compile(r"(\d+(?:[.,]\d+)?)")
_GROUPED_DOT_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+$")
_GROUPED_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")


def _clean_text(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, list):
        parts = [str(item).strip() for item in raw if item is not None and str(item).strip()]
        return " ".join(parts).strip()
    return str(raw).strip()


def parse_amount(raw: Any, *, allow_negative_as_abs: bool = False) -> float | None:
    """Parse Indonesian or English monetary strings into non-negative floats."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
        if not math.isfinite(value):
            return None
        if value < 0:
            return abs(value) if allow_negative_as_abs else None
        return value

    if isinstance(raw, list):
        for entry in reversed(raw):
            parsed = parse_amount(entry, allow_negative_as_abs=allow_negative_as_abs)
            if parsed is not None:
                return parsed
        return None

    text = str(raw).strip()
    if not text:
        return None

    is_negative = False
    if text.startswith("(") and text.endswith(")"):
        is_negative = True
        text = text[1:-1].strip()

    text = _CURRENCY_PREFIX_RE.sub("", text)
    text = text.replace(" ", "")
    text = _NON_NUMERIC_CHARS_RE.sub("", text)

    if not text:
        return None

    if text.startswith("-"):
        is_negative = True
        text = text.lstrip("-")
    if not text:
        return None

    normalized: str
    if "." in text and "," in text:
        last_dot = text.rfind(".")
        last_comma = text.rfind(",")
        if last_comma > last_dot:
            normalized = text.replace(".", "").replace(",", ".")
        else:
            normalized = text.replace(",", "")
    elif "." in text:
        if _GROUPED_DOT_RE.match(text) or text.count(".") > 1:
            normalized = text.replace(".", "")
        else:
            normalized = text
    elif "," in text:
        if _GROUPED_COMMA_RE.match(text) or text.count(",") > 1:
            normalized = text.replace(",", "")
        else:
            normalized = text.replace(",", ".")
    else:
        normalized = text

    try:
        value = float(normalized)
    except ValueError:
        return None

    if not math.isfinite(value):
        return None
    if is_negative:
        return abs(value) if allow_negative_as_abs else None
    return value


def parse_quantity(raw: Any) -> float | None:
    """Extract numeric quantity from values like '2', '2x', 'x2', or '1.5'."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            return None
        return value
    if isinstance(raw, list):
        for entry in raw:
            parsed = parse_quantity(entry)
            if parsed is not None:
                return parsed
        return None

    text = str(raw).strip().lower()
    if not text:
        return None

    match = _LEADING_NUMBER_RE.search(text)
    if not match:
        return None

    num_str = match.group(1).replace(",", ".")
    try:
        value = float(num_str)
    except ValueError:
        return None

    if not math.isfinite(value) or value <= 0:
        return None
    return value


def _merge_section_dicts(raw_section: Any) -> dict[str, Any]:
    if isinstance(raw_section, dict):
        return dict(raw_section)
    if isinstance(raw_section, list):
        merged: dict[str, Any] = {}
        for entry in raw_section:
            if isinstance(entry, dict):
                for key, value in entry.items():
                    if value is not None and value != "":
                        merged[key] = value
        return merged
    return {}


def _extract_items(raw_menu: Any) -> list[ReceiptItem]:
    if isinstance(raw_menu, dict):
        entries = [raw_menu]
    elif isinstance(raw_menu, list):
        entries = [entry for entry in raw_menu if isinstance(entry, dict)]
    else:
        return []

    items: list[ReceiptItem] = []
    for entry in entries:
        name = _clean_text(entry.get("nm"))
        quantity = parse_quantity(entry.get("cnt"))
        unit_price = parse_amount(entry.get("unitprice"))
        raw_price_value = entry.get("price")
        raw_price = _clean_text(raw_price_value) or None
        total_price = parse_amount(raw_price_value)
        discount = parse_amount(entry.get("discountprice"), allow_negative_as_abs=True)

        if total_price is None and unit_price is not None and quantity is not None:
            total_price = round(unit_price * quantity, 2)

        if not name and total_price is None and unit_price is None:
            continue

        items.append(
            ReceiptItem(
                name=name or "Unknown Item",
                quantity=quantity,
                unitPrice=unit_price,
                totalPrice=total_price,
                discount=discount,
                rawPrice=raw_price,
            )
        )

    return items


def _extract_payment(total_section: dict[str, Any]) -> ReceiptPayment:
    cash_paid = parse_amount(total_section.get("cashprice"))
    card_paid = parse_amount(total_section.get("creditcardprice"))
    emoney_paid = parse_amount(total_section.get("emoneyprice"))
    change_amount = parse_amount(total_section.get("changeprice"))

    method: PaymentMethod = "unknown"
    paid_amount: float | None = None

    if emoney_paid is not None:
        method = "emoney"
        paid_amount = emoney_paid
    elif card_paid is not None:
        method = "card"
        paid_amount = card_paid
    elif cash_paid is not None or change_amount is not None:
        method = "cash"
        paid_amount = cash_paid

    return ReceiptPayment(
        method=method,
        paidAmount=paid_amount,
        changeAmount=change_amount,
    )


def normalize_cord_prediction(raw_prediction: Any) -> ParsedReceipt:
    """Convert raw Donut CORD-v2 token2json output into the normalized receipt schema."""
    payload = raw_prediction if isinstance(raw_prediction, dict) else {}

    items = _extract_items(payload.get("menu"))
    sub_total_section = _merge_section_dicts(payload.get("sub_total"))
    total_section = _merge_section_dicts(payload.get("total"))

    subtotal = parse_amount(sub_total_section.get("subtotal_price"))
    tax = parse_amount(sub_total_section.get("tax_price"))
    service_charge = parse_amount(sub_total_section.get("service_price"))
    discount = parse_amount(sub_total_section.get("discount_price"), allow_negative_as_abs=True)

    extracted_total = parse_amount(total_section.get("total_price"))
    payment = _extract_payment(total_section)

    item_prices = [item.totalPrice for item in items if item.totalPrice is not None]
    items_sum = round(sum(item_prices), 2) if item_prices else None

    total: float | None
    total_source: TotalSource

    if extracted_total is not None and extracted_total > 0:
        total = extracted_total
        total_source = "extracted"
    elif subtotal is not None:
        computed = subtotal + (tax or 0.0) + (service_charge or 0.0) - (discount or 0.0)
        total = round(max(0.0, computed), 2)
        total_source = "computed_from_subtotal"
    elif items_sum is not None and items_sum > 0:
        total = items_sum
        total_source = "computed_from_items"
    else:
        total = None
        total_source = "none"

    warnings: list[ReceiptWarning] = []

    if not items:
        warnings.append(
            ReceiptWarning(
                code="NO_ITEMS_DETECTED",
                message="No line items could be extracted from the receipt.",
            )
        )

    if total is None or total <= 0:
        warnings.append(
            ReceiptWarning(
                code="MISSING_TOTAL",
                message="Total amount could not be determined from the receipt.",
            )
        )

    if total_source == "extracted" and total is not None and total > 0:
        base_amount = items_sum if items_sum is not None else subtotal
        if base_amount is not None:
            expected_total = (
                base_amount + (tax or 0.0) + (service_charge or 0.0) - (discount or 0.0)
            )
            diff = abs(expected_total - total)
            tolerance = max(500.0, total * 0.02)
            if diff > tolerance:
                warnings.append(
                    ReceiptWarning(
                        code="AMOUNT_MISMATCH",
                        message=(
                            f"Computed total ({expected_total:.2f}) differs from "
                            f"extracted total ({total:.2f}) by {diff:.2f}."
                        ),
                    )
                )

    return ParsedReceipt(
        items=items,
        subtotal=subtotal,
        tax=tax,
        serviceCharge=service_charge,
        discount=discount,
        total=total,
        totalSource=total_source,
        payment=payment,
        warnings=warnings,
    )
