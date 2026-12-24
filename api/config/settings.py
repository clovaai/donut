"""Environment-driven configuration for the receipt parsing API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        parsed = int(value.strip())
        return parsed if parsed > 0 else default
    except ValueError:
        return default


DEFAULT_ALLOWED_MIME_TYPES: frozenset[str] = frozenset({"image/jpeg", "image/png", "image/webp"})


@dataclass(frozen=True)
class Settings:
    model_id: str = "naver-clova-ix/donut-base-finetuned-cord-v2"
    receipt_api_key: str = ""
    require_api_key: bool = True
    max_file_size_bytes: int = 8 * 1024 * 1024
    max_image_side: int = 1600
    load_model_on_startup: bool = True
    allowed_mime_types: frozenset[str] = field(default_factory=lambda: DEFAULT_ALLOWED_MIME_TYPES)


def load_settings() -> Settings:
    return Settings(
        model_id=os.getenv("MODEL_ID", "naver-clova-ix/donut-base-finetuned-cord-v2").strip()
        or "naver-clova-ix/donut-base-finetuned-cord-v2",
        receipt_api_key=os.getenv("RECEIPT_API_KEY", "").strip(),
        require_api_key=_parse_bool(os.getenv("REQUIRE_API_KEY"), default=True),
        max_file_size_bytes=_parse_int(os.getenv("MAX_FILE_SIZE_BYTES"), default=8 * 1024 * 1024),
        max_image_side=_parse_int(os.getenv("MAX_IMAGE_SIDE"), default=1600),
        load_model_on_startup=_parse_bool(os.getenv("LOAD_MODEL_ON_STARTUP"), default=True),
    )
