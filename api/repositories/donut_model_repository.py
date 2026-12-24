"""Repository encapsulating Donut CORD-v2 model loading and raw inference."""

from __future__ import annotations

import re
from io import BytesIO
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

TASK_PROMPT = "<s_cord-v2>"
_FIRST_TAG_RE = re.compile(r"<.*?>")


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


class DonutModelRepository:
    """Encapsulates Donut model lifecycle, image preprocessing, and prediction."""

    def __init__(self, model_id: str, max_image_side: int = 1600) -> None:
        self.model_id = model_id
        self.max_image_side = max_image_side
        self.processor: Any = None
        self.model: Any = None
        self.device: str = "cpu"
        self.loaded: bool = False

    def load(self) -> None:
        import torch
        from transformers import (
            DonutProcessor,
            VisionEncoderDecoderModel,
        )

        processor = DonutProcessor.from_pretrained(self.model_id)
        model = VisionEncoderDecoderModel.from_pretrained(self.model_id)

        if torch.cuda.is_available():
            self.device = "cuda"
            model.half()
        else:
            self.device = "cpu"

        model.to(self.device)
        model.eval()

        self.processor = processor
        self.model = model
        self.loaded = True

    def preprocess_image(self, image_bytes: bytes) -> Image.Image:
        if not image_bytes:
            raise InvalidImageError("Uploaded image file is empty.")

        try:
            with Image.open(BytesIO(image_bytes)) as img:
                oriented = ImageOps.exif_transpose(img)
                rgb = oriented.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError("Uploaded file is not a valid image.") from exc

        width, height = rgb.size
        longest_side = max(width, height)
        if longest_side > self.max_image_side:
            scale = self.max_image_side / float(longest_side)
            new_size = (
                max(1, round(width * scale)),
                max(1, round(height * scale)),
            )
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)

        return rgb

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if not self.loaded or self.processor is None or self.model is None:
            raise RuntimeError("Model is not loaded yet.")

        import torch

        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        if self.device == "cuda":
            pixel_values = pixel_values.half()
        pixel_values = pixel_values.to(self.device)

        decoder_input_ids = self.processor.tokenizer(
            TASK_PROMPT, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=self.model.decoder.config.max_position_embeddings,
                early_stopping=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=1,
                bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
            )

        sequence = self.processor.batch_decode(outputs.sequences)[0]
        sequence = sequence.replace(self.processor.tokenizer.eos_token, "").replace(
            self.processor.tokenizer.pad_token, ""
        )
        sequence = _FIRST_TAG_RE.sub("", sequence, count=1).strip()

        parsed = self.processor.token2json(sequence)
        if isinstance(parsed, dict):
            return parsed
        return {"raw": parsed}
