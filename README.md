# Yichun-RAG

Enterprise-grade Retrieval-Augmented Generation (RAG) service in Python, migrated and re-architected from a
Java/Spring AI RAG module.

## Features

- **Ingestion**: TXT / Markdown / JSON / HTML / PDF / DOCX readers, CJK-aware cleaner, seven chunking strategies
  (overlap, recursive, sentence, markdown header, parent-child, word header, multimodal), content-hash idempotency,
  optional PDF multimodal processing (extract images, describe with qwen-vl, keep `<image>` tags atomic).
- **Retrieval**: pgvector similarity retrieval with metadata filters, Elasticsearch BM25 with IK analyzer,
  hybrid retrieval with Reciprocal Rank Fusion, qwen3-rerank reranking, MMR-style diversity reranking
  (`diversity` 0-1), graceful degradation.
- **Query understanding**: history-aware rewrite, decomposition, multi-query expansion, step-back prompting,
  vector / graph / relational intent routing.
- **Orchestration**: composable pipeline presets (`naive`, `rewrite`, `multi_query`, `step_back`, `decompose`,
  `hybrid`, `advanced`, `multimodal`), citation-aware answers with out-of-range citation cleanup, SSE streaming
  with response-cache replay, prompt-injection guardrails (input sanitization + `<reference_data>` isolation).
- **GraphRAG & Text2SQL**: Neo4j parameterized graph retrieval, read-only SQL generation with schema introspection
  and defense-in-depth guard (single SELECT, forbidden keywords, read-only transaction, statement timeout).
- **Platform**: API-key auth, CORS, rate limiting, upload validation, batch upload with per-file results,
  request IDs, structured JSON logs, Prometheus metrics, Redis response cache with corpus-version invalidation,
  async ingestion jobs, answer feedback loop (up/down + stats), database-probing readiness endpoint,
  offline evaluation, built-in web console at `/console`.

## Quick start

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/). Optional infra: PostgreSQL + pgvector (5433),
Elasticsearch 8 with IK (9200), Neo4j (7687), MinIO (9000), Redis (6379).

```bash
cp .env.example .env          # set DASHSCOPE_API_KEY and any infra credentials
uv sync
uv run alembic upgrade head   # create documents / chunks / HNSW index
uv run pytest -m "not integration"
uv run uvicorn rag_service.main:app --port 8001
```

Open http://localhost:8001/docs for Swagger UI and http://localhost:8001/console for the built-in web console
(batch upload, search playground, streaming chat with citations, feedback). Health: `GET /health/live`,
`GET /health/ready` (probes PostgreSQL, returns 503 when degraded). Metrics: `GET /metrics`.

> Windows note: if `uv run` cannot spawn the venv interpreter in your shell, create the venv with
> `python -m venv .venv`, install with `uv pip install --python .venv/Scripts/python.exe -e .`, and use
> `make check` / `make run` which invoke the venv Python explicitly.

Infrastructure with Docker: `docker compose up -d` (pgvector, Elasticsearch + IK, Neo4j, MinIO, Redis).
Full stack including the API container: `docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build`.

## API overview (`/api/v1`)

| Method | Path | Description |
|---|---|---|
| GET | `/health/live`, `/health/ready` | liveness / readiness |
| POST | `/api/v1/documents` | upload + ingest a document (sync) |
| POST | `/api/v1/documents/batch` | batch upload; per-file success/failure results |
| GET | `/api/v1/documents` | list documents |
| GET | `/api/v1/documents/{id}` | document detail + chunks |
| DELETE | `/api/v1/documents/{id}` | delete document, chunks, keyword index |
| POST | `/api/v1/documents/ingest-jobs` | submit async ingestion job |
| GET | `/api/v1/jobs/{id}` | job status / progress |
| POST | `/api/v1/retrieval/search` | vector / keyword / hybrid search (+ optional rerank, diversity) |
| POST | `/api/v1/chat` | RAG chat, `mode` preset, `stream=true` for SSE |
| GET | `/api/v1/chat/presets` | list pipeline presets |
| GET | `/api/v1/metadata/retrieve` | metadata-filtered retrieval |
| POST | `/api/v1/router/route` | query intent routing decision |
| POST | `/api/v1/graph/init` | load demo movie graph |
| GET | `/api/v1/graph/ask` | GraphRAG QA |
| POST | `/api/v1/sql/query` | Text2SQL (read-only) |
| POST | `/api/v1/ask` | unified vector/graph/SQL endpoint with fallback |
| POST | `/api/v1/files` | upload file to MinIO |
| GET | `/api/v1/files/{object}/download-url` | presigned download URL |
| POST | `/api/v1/feedback` | record answer rating (up/down) with optional comment |
| GET | `/api/v1/feedback/stats` | aggregate feedback counts and up-rate |
| POST | `/api/v1/debug/*` | parse/clean/split inspection (DEBUG_ENDPOINTS=true) |

All JSON APIs return `{code, message, data, request_id}`. Set `API_KEYS` to require `X-API-Key` (or
`Authorization: Bearer`). Details and curl examples: `docs/api.md`.

## Architecture

```
HTTP (FastAPI) → api/v1 routers → application services → domain models + ports
                                     ├── DashScope adapter (chat / embedding / rerank / vision)
                                     ├── PostgreSQL + pgvector repository
                                     ├── Elasticsearch keyword store
                                     ├── Neo4j graph store
                                     ├── MinIO object storage
                                     └── Redis cache / job store
```

Source layout: `src/rag_service/{core,domain,ingestion,retrieval,generation,infrastructure,observability,evaluation,api}`.

## Development

```bash
make check        # ruff + mypy + unit tests
make test         # unit tests only
make run          # dev server on :8001
uv run pytest -m integration   # requires live PostgreSQL (+ optionally other services)
uv run python -m rag_service.evaluation --dataset examples/eval/golden.jsonl --output eval-report.json
```

Commit convention: Conventional Commits (`feat(scope): ...`). Every milestone is tagged (`v0.1.0` … `v1.1.0`).
See `CHANGELOG.md` for the full incremental history and `docs/` for architecture, API, runbook and ADRs.
CI enforces ruff (lint + format), mypy and unit tests with an 85% coverage floor.

## License

MIT
