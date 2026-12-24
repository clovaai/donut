# Deploying to Hugging Face Spaces (Docker + FastAPI)

This service runs `naver-clova-ix/donut-base-finetuned-cord-v2` behind FastAPI on port `7860`.

## 1. Space Configuration

Create a **Private** Docker Space on Hugging Face Spaces (CPU Basic free tier is supported).

In the Space repository's `README.md`, add the following YAML frontmatter:

```yaml
---
title: My Finance Receipt Donut API
emoji: 🧾
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---
```

## 2. Files to Push to the Space

- `Dockerfile`
- `requirements-api.txt`
- `api/` (all files inside `api/`)

## 3. Space Secrets & Variables

In **Space Settings → Variables and secrets**, configure:

- **Secret** `RECEIPT_API_KEY`: Strong random secret shared with `my_finance.web`.
- **Variable** `MODEL_ID` *(optional)*: Defaults to `naver-clova-ix/donut-base-finetuned-cord-v2`.
- **Variable** `REQUIRE_API_KEY` *(optional)*: Defaults to `true`.
- **Variable** `MAX_FILE_SIZE_BYTES` *(optional)*: Defaults to `8388608` (8 MB).
- **Variable** `MAX_IMAGE_SIDE` *(optional)*: Defaults to `1600`.

## 4. Access Token for Next.js (`my_finance.web`)

Because the Space is **Private**, generate a fine-grained **Read** Hugging Face token and set it as `HF_SPACE_TOKEN` in `my_finance.web`, alongside:

```env
RECEIPT_API_URL=https://<your-username>-<your-space>.hf.space
RECEIPT_API_KEY=<same-secret-as-space>
HF_SPACE_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxx
RECEIPT_API_TIMEOUT_MS=55000
```

## 5. Local Verification

```bash
pip install -r requirements-api.txt pytest httpx
REQUIRE_API_KEY=false LOAD_MODEL_ON_STARTUP=true uvicorn api.main:app --host 0.0.0.0 --port 7860
```

Endpoints:
- `GET /health` — Public readiness check (`200` when model loaded, `503` while loading).
- `POST /v1/receipts/parse` — Requires `X-API-Key` header and `multipart/form-data` field `file` (`image/jpeg`, `image/png`, `image/webp`).
