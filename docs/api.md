# API Guide

Base URL: `http://localhost:8001`. JSON endpoints return:

```json
{"code": 0, "message": "ok", "data": {}, "request_id": "..."}
```

Set `API_KEYS=k1,k2` to enforce `X-API-Key: k1` (or `Authorization: Bearer k1`) on `/api/v1/*`. Health, `/metrics`
and `/console` stay open. Errors use non-zero codes (`40000` bad request, `40100` unauthorized, `40400` not found,
`41300` too large, `42200` validation, `42900` rate limited, `50000` internal, `50200` upstream, `50300` unconfigured).

Built-in web console: `GET /console` (batch upload, retrieval playground, streaming chat, feedback).

## Ingest

```bash
curl -X POST http://localhost:8001/api/v1/documents \
  -F "file=@examples/corpus/employee_handbook.md" \
  -F "splitter=markdown" -F "chunk_size=500" -F "chunk_overlap=50"
# -> data: {document_id, status, chunk_count, skipped}

curl -X POST http://localhost:8001/api/v1/documents/ingest-jobs -F "file=@big.pdf"
curl http://localhost:8001/api/v1/jobs/<job_id>
```

Other document endpoints: `GET /api/v1/documents?offset=0&limit=20`, `GET /api/v1/documents/{id}`,
`DELETE /api/v1/documents/{id}`.

Batch upload (each file succeeds or fails independently; limit `MAX_BATCH_FILES`, default 20):

```bash
curl -X POST http://localhost:8001/api/v1/documents/batch \
  -F "files=@examples/corpus/employee_handbook.md" -F "files=@examples/corpus/expense_policy.md"
# -> data: {total, succeeded, failed, items: [{file_name, ok, document_id?, status?, chunk_count?, skipped?, error?, code?}]}
```

## Retrieval

```bash
curl -X POST http://localhost:8001/api/v1/retrieval/search \
  -H "Content-Type: application/json" \
  -d '{"query":"报销需要什么发票","mode":"hybrid","rerank":true,"top_k":5,"threshold":0.0,
       "filters":{"file_name":"expense_policy.md"}}'
```

`mode`: `vector` | `keyword` | `hybrid`. `diversity` (0.0–1.0, default 0) enables MMR-style novelty reranking:
when greater than 0 the service over-fetches candidates and prefers results that are dissimilar from already
selected chunks. `filters` keys: `document_id`, `file_name`, `doc_type`, `tags` (string or list),
or any chunk metadata key (scalar values). Also available as `GET /api/v1/metadata/retrieve?query=...&file_name=...&tags=a,b`.

## Chat

```bash
curl -X POST http://localhost:8001/api/v1/chat -H "Content-Type: application/json" \
  -d '{"question":"报销需要提供什么材料？","mode":"advanced","top_k":5,"threshold":0.3}'

# SSE stream
curl -N -X POST http://localhost:8001/api/v1/chat -H "Content-Type: application/json" \
  -d '{"question":"报销需要提供什么材料？","mode":"hybrid","stream":true}'
```

Modes / presets: `naive`, `rewrite`, `multi_query`, `step_back`, `decompose`, `hybrid`, `advanced`, `multimodal`.
`history: [{"role":"user|assistant","content":"..."}]` enables multi-turn context.
SSE events: `sources` → `token`* → `done` (or `error`); cache replays mark `sources`/`done` with `"cached": true`.

Guardrails: questions are sanitized (zero-width/control characters stripped, length capped) and wrapped with
reference text inside `<reference_data>` boundaries; retrieved text cannot break out of the block. When
`RAG_CITATION_ENABLED=true` (default) markers such as `[7]` that exceed the provided source count are removed and
reported in `citation_report` (`used`, `invalid`, `removed`, `source_count`).

## Routing, graph and SQL

```bash
curl -X POST http://localhost:8001/api/v1/router/route -H "Content-Type: application/json" \
  -d '{"question":"英雄的导演还执导过哪些电影？"}'

curl -X POST http://localhost:8001/api/v1/graph/init
curl "http://localhost:8001/api/v1/graph/ask?movie_name=英雄"

curl -X POST http://localhost:8001/api/v1/sql/query -H "Content-Type: application/json" \
  -d '{"question":"文档表一共有多少条记录？"}'

curl -X POST http://localhost:8001/api/v1/ask -H "Content-Type: application/json" \
  -d '{"question":"文档表一共有多少条记录？"}'
```

`/api/v1/ask` returns `route`, `answer`, `sources`, `graph_context`, `sql_result`, `fallback`.

## Feedback

```bash
curl -X POST http://localhost:8001/api/v1/feedback -H "Content-Type: application/json" \
  -d '{"question":"报销需要什么材料？","answer":"需要提供发票 [1]。","rating":"up","mode":"hybrid","sources":["<chunk_id>"]}'

curl http://localhost:8001/api/v1/feedback/stats
# -> data: {total, up, down, up_rate}
```

## Files

```bash
curl -X POST http://localhost:8001/api/v1/files -F "file=@report.pdf"
curl "http://localhost:8001/api/v1/files/<object_name>/download-url?expires=600"
```

## Debug (only when `DEBUG_ENDPOINTS=true`)

`POST /api/v1/debug/parse`, `/api/v1/debug/clean`, `/api/v1/debug/split` with multipart `file`
(+ `strategy`, `chunk_size`, `overlap` for split).

## Health

- `GET /health/live` — liveness, always 200 while the process is running.
- `GET /health/ready` — probes PostgreSQL with a `SELECT 1` bounded by `HEALTH_TIMEOUT_SECONDS` (default 1.0).
  Returns 200 with `status=ready` or 503 with `status=degraded` and `checks.database=unavailable`.
