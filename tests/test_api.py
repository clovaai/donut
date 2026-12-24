"""Integration tests for FastAPI receipt endpoints using a mocked model service."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.config.settings import Settings
from api.main import create_app
from api.repositories.donut_model_repository import DonutModelRepository


class FakeDonutModelRepository(DonutModelRepository):
    def __init__(self, loaded: bool = True, prediction: dict[str, Any] | None = None) -> None:
        super().__init__(model_id="test/donut-cord-v2", max_image_side=1600)
        self.loaded = loaded
        self.device = "cpu"
        self._prediction = prediction or {
            "menu": [
                {
                    "nm": "Es Kopi Susu",
                    "cnt": "2",
                    "unitprice": "18.000",
                    "price": "36.000",
                }
            ],
            "sub_total": {"subtotal_price": "36.000", "tax_price": "3.600"},
            "total": {
                "total_price": "39.600",
                "cashprice": "50.000",
                "changeprice": "10.400",
            },
        }

    def predict(self, image: Image.Image) -> dict[str, Any]:
        return self._prediction


def _make_png_bytes(size: tuple[int, int] = (20, 20)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color="white").save(buf, format="PNG")
    return buf.getvalue()


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "model_id": "test/donut-cord-v2",
        "receipt_api_key": "secret-key",
        "require_api_key": True,
        "max_file_size_bytes": 1024 * 1024,
        "max_image_side": 1600,
        "load_model_on_startup": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_health_ok_and_loading() -> None:
    app_ready = create_app(_make_settings(), FakeDonutModelRepository(loaded=True))
    with TestClient(app_ready) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json() == {
            "status": "ok",
            "model": "test/donut-cord-v2",
            "modelLoaded": True,
            "device": "cpu",
        }

    app_loading = create_app(_make_settings(), FakeDonutModelRepository(loaded=False))
    with TestClient(app_loading) as client:
        res = client.get("/health")
        assert res.status_code == 503
        assert res.json()["status"] == "loading"
        assert res.json()["modelLoaded"] is False


def test_parse_requires_valid_api_key() -> None:
    app = create_app(_make_settings(), FakeDonutModelRepository(loaded=True))
    with TestClient(app) as client:
        files = {"file": ("receipt.png", _make_png_bytes(), "image/png")}
        res_missing = client.post("/v1/receipts/parse", files=files)
        assert res_missing.status_code == 401
        assert res_missing.json()["code"] == "UNAUTHORIZED"

        res_wrong = client.post(
            "/v1/receipts/parse",
            files=files,
            headers={"X-API-Key": "wrong"},
        )
        assert res_wrong.status_code == 401
        assert res_wrong.json()["code"] == "UNAUTHORIZED"


def test_parse_rejects_model_not_ready() -> None:
    app = create_app(_make_settings(), FakeDonutModelRepository(loaded=False))
    with TestClient(app) as client:
        files = {"file": ("receipt.png", _make_png_bytes(), "image/png")}
        res = client.post(
            "/v1/receipts/parse",
            files=files,
            headers={"X-API-Key": "secret-key"},
        )
        assert res.status_code == 503
        assert res.json()["code"] == "MODEL_NOT_READY"


def test_parse_validates_mime_size_and_image_bytes() -> None:
    app = create_app(
        _make_settings(max_file_size_bytes=200),
        FakeDonutModelRepository(loaded=True),
    )
    with TestClient(app) as client:
        headers = {"X-API-Key": "secret-key"}

        res_mime = client.post(
            "/v1/receipts/parse",
            files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
            headers=headers,
        )
        assert res_mime.status_code == 400
        assert res_mime.json()["code"] == "INVALID_FILE_TYPE"

        res_large = client.post(
            "/v1/receipts/parse",
            files={"file": ("big.png", b"x" * 201, "image/png")},
            headers=headers,
        )
        assert res_large.status_code == 413
        assert res_large.json()["code"] == "FILE_TOO_LARGE"

        res_corrupt = client.post(
            "/v1/receipts/parse",
            files={"file": ("bad.png", b"not-an-image", "image/png")},
            headers=headers,
        )
        assert res_corrupt.status_code == 400
        assert res_corrupt.json()["code"] == "INVALID_IMAGE"


def test_parse_success_matches_contract() -> None:
    app = create_app(_make_settings(), FakeDonutModelRepository(loaded=True))
    with TestClient(app) as client:
        res = client.post(
            "/v1/receipts/parse",
            files={"file": ("receipt.png", _make_png_bytes(), "image/png")},
            headers={"X-API-Key": "secret-key"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["model"] == "test/donut-cord-v2"
        assert isinstance(data["processingTimeMs"], int)
        assert data["parsed"]["total"] == 39600.0
        assert data["parsed"]["totalSource"] == "extracted"
        assert data["parsed"]["payment"]["method"] == "cash"
        assert len(data["parsed"]["items"]) == 1
        assert data["parsed"]["items"][0]["name"] == "Es Kopi Susu"
        assert "rawPrediction" in data


@pytest.mark.parametrize("mime", ["image/jpeg", "image/webp"])
def test_parse_accepts_jpeg_and_webp(mime: str) -> None:
    buf = BytesIO()
    fmt = "JPEG" if mime == "image/jpeg" else "WEBP"
    Image.new("RGB", (20, 20), color="white").save(buf, format=fmt)

    app = create_app(_make_settings(), FakeDonutModelRepository(loaded=True))
    with TestClient(app) as client:
        res = client.post(
            "/v1/receipts/parse",
            files={"file": (f"receipt.{fmt.lower()}", buf.getvalue(), mime)},
            headers={"X-API-Key": "secret-key"},
        )
        assert res.status_code == 200
