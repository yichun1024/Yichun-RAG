# Runbook

## Prerequisites

- Python 3.12+ (3.13 supported), uv
- PostgreSQL 16/17 with `pgvector` extension (local default port 5433)
- Optional: Elasticsearch 8 + IK plugin, Neo4j 5, MinIO, Redis 7

## Local setup

```bash
cp .env.example .env
# Required for real answers: DASHSCOPE_API_KEY
uv sync
uv run alembic upgrade head
uv run uvicorn rag_service.main:app --host 0.0.0.0 --port 8001
```

Or with Docker for dependencies: `docker compose up -d` (the Elasticsearch image installs the IK plugin at build time).
For an existing database created before this service, run `alembic upgrade head`; migrations only add `documents`,
`chunks` and supporting indexes and do not touch legacy tables such as `vector_st`.

## Configuration notes

| Variable | Purpose |
|---|---|
| `DASHSCOPE_API_KEY` | chat / embedding / rerank / vision; endpoints return 503 when missing |
| `KEYWORD_ENABLED=true` | enable Elasticsearch dual-write, keyword and hybrid retrieval |
| `MULTIMODAL_PDF_ENABLED=true` | route PDF ingestion through vision-based image description |
| `CACHE_ENABLED=true` | enable Redis response cache and Redis-backed job records |
| `API_KEYS` | comma-separated keys; enables auth on `/api/v1/*` |
| `RATE_LIMIT_RPM` | per-key/IP requests per minute (in-process sliding window) |
| `DEBUG_ENDPOINTS=true` | expose `/api/v1/debug/*` |
| `RAG_*` | top_k, candidate_k, threshold, chunk size/overlap, splitter, rerank toggle, context budget |

## Monitoring

- `GET /metrics`: `rag_http_requests_total{method,path,status}`, `rag_request_duration_seconds`,
  `rag_retrieval_calls_total{mode}`, `rag_retrieval_results{mode}`, `rag_llm_tokens_total{mode}`.
- Logs are JSON (structlog) with `request_id`; forward the `X-Request-ID` header from clients for correlation.
- Readiness `GET /health/ready` always returns quickly; dependency checks are bounded by request timeouts.

## Failure handling

- Check `documents.status` / `error` via `GET /api/v1/documents/{id}` for failed ingestion.
- If `metadata.keyword_indexed=false`, Elasticsearch was unavailable; re-ingest with `force`-equivalent by uploading
  a changed document or delete + re-upload (dedupe is content-hash based).
- Circuit breakers open after consecutive failures for rerank (3) and store legs (5) and recover automatically.
- Cache errors never fail requests. Clear cache by flushing Redis `rag:cache:*` or bumping `rag:version:corpus`.

## Evaluation

```bash
uv run python -m rag_service.evaluation --dataset examples/eval/golden.jsonl \
  --output eval-report.json --top-k 5 --threshold 0.0
uv run python -m rag_service.evaluation --dataset examples/eval/golden.jsonl \
  --output eval-report.json --baseline eval-baseline.json   # exit code 2 on regression
```

## Security checklist

- Rotate any API keys that appeared in legacy source files; never commit `.env`.
- Use a dedicated PostgreSQL role with CRUD on this service's tables only; Text2SQL also enforces read-only
  transactions and a statement timeout.
- Terminate TLS at the edge proxy; set explicit `CORS_ORIGINS` and `API_KEYS` in production.
