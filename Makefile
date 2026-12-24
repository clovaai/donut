PYTHON_VERSION := 3.11
VENV := .venv
PY := $(VENV)/bin/python
UV := uv

.PHONY: setup lint format typecheck test check run

setup:
	$(UV) venv --python $(PYTHON_VERSION) $(VENV)
	$(UV) pip install --python $(PY) \
		"fastapi>=0.115.0,<1.0.0" \
		"uvicorn[standard]>=0.30.0,<1.0.0" \
		"python-multipart>=0.0.9,<1.0.0" \
		"pydantic>=2.7.0,<3.0.0" \
		"pillow>=10.3.0,<14.0.0" \
		"anyio>=4.4.0,<5.0.0" \
		"httpx>=0.27.0,<1.0.0" \
		"pytest>=8.0.0,<10.0.0" \
		"ruff>=0.6.0,<1.0.0" \
		"mypy>=1.11.0,<3.0.0"

lint:
	$(VENV)/bin/ruff check api tests
	$(VENV)/bin/ruff format --check api tests

format:
	$(VENV)/bin/ruff format api tests
	$(VENV)/bin/ruff check --fix api tests

typecheck:
	$(VENV)/bin/mypy api tests

test:
	$(VENV)/bin/pytest -v

check: lint typecheck test

run:
	REQUIRE_API_KEY=false $(VENV)/bin/uvicorn api.main:app --reload --host 0.0.0.0 --port 7860
