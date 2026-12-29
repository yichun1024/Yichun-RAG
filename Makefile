.PHONY: install lint format typecheck test check run

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy src

test:
	uv run pytest -m "not integration"

check: lint typecheck test

run:
	uv run uvicorn rag_service.main:app --host 0.0.0.0 --port 8001 --reload
