.PHONY: install lint format typecheck test check run

ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python.exe
else
PY := .venv/bin/python
endif

install:
	uv sync

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

typecheck:
	$(PY) -m mypy src

test:
	$(PY) -m pytest -m "not integration"

check: lint typecheck test

run:
	$(PY) -m uvicorn rag_service.main:app --host 0.0.0.0 --port 8001 --reload
