# Yichun-RAG

Enterprise-grade Retrieval-Augmented Generation (RAG) service in Python, migrated and re-architected from a
Java/Spring AI RAG module.

Capabilities: multi-format document ingestion, CJK-aware cleaning, multiple chunking strategies, vector/keyword/hybrid
retrieval, RRF fusion + rerank, query understanding, composable RAG pipelines, GraphRAG, Text2SQL, multimodal QA,
plus API-key auth, rate limiting, observability, degradation and offline evaluation.

Every commit on `main` is a runnable, tested increment. See `CHANGELOG.md` for the commit-level history.

## Quick start

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/). Optional infra for full features: PostgreSQL + pgvector,
Elasticsearch 8 with IK, Neo4j, MinIO, Redis.

```bash
cp .env.example .env         # then set DASHSCOPE_API_KEY etc.
uv sync                       # install runtime + dev dependencies
uv run pytest -m "not integration"
uv run uvicorn rag_service.main:app --port 8001
```

Open http://localhost:8001/docs for the OpenAPI UI. Health: `GET /health/live`, `GET /health/ready`.

> On Windows, if `uv run` cannot launch the venv interpreter, create the venv with `python -m venv .venv`, install
> with `uv pip install --python .venv/Scripts/python.exe -e .`, and use `make <target>` which calls the venv python.

## Architecture

```text
HTTP (FastAPI)
  └─ api/v1 routers ──► application services ──► domain models + ports
                                                   ├─ llm (DashScope chat / embedding / rerank / vision)
                                                   ├─ vector store (PostgreSQL + pgvector)
                                                   ├─ keyword store (Elasticsearch + IK)
                                                   ├─ graph store (Neo4j)
                                                   ├─ object storage (MinIO)
                                                   └─ cache / jobs (Redis)
```

- `src/rag_service/core` — settings, logging, errors, response envelope, middleware, security
- `src/rag_service/domain` — Pydantic models and adapter protocols (ports)
- `src/rag_service/ingestion` — readers, cleaner, splitters, pipeline
- `src/rag_service/retrieval` — vector, keyword, hybrid, fusion, rerank, rewrite, router
- `src/rag_service/generation` — prompts, answer pipeline, text2sql, graphrag
- `src/rag_service/infrastructure` — concrete adapters
- `tests/` — unit tests and integration tests (`-m integration` needs live services)

Detailed design: `docs/architecture.md`.

## Development

```bash
make check     # lint + mypy + unit tests
make test      # unit tests only
make run       # dev server on :8001
```

Commit convention: Conventional Commits (`feat(scope): ...`). Each milestone is tagged (`v0.1.0` … `v1.0.0`).

## License

MIT
