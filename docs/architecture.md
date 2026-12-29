# Architecture

## Layering

```
api/            FastAPI routers, request schemas, response envelope
core/           settings, logging, errors, middleware, security, resilience, container (DI)
domain/         Pydantic models + adapter Protocols (ports)
ingestion/      readers, cleaner, splitters, multimodal PDF processor, pipeline
retrieval/      vector / keyword / hybrid retrievers, RRF, rerank, rewrite, router, metadata, presets
generation/     prompts, RagService, GraphRAG, Text2SQL, AskService
infrastructure/ DashScope client, PostgreSQL repository, ES, Neo4j, MinIO, Redis cache, job stores
observability/  Prometheus metrics
evaluation/     metrics, runner, CLI
```

Routes depend on `core.container.Container`, which wires adapters and services from `Settings`. Tests construct a
`Container` with in-memory fakes (`tests/fakes.py`), so unit tests need no external services.

## Data model

- `documents(id, source_type, file_name, content_hash UNIQUE, source_uri, status, error, metadata JSONB, timestamps)`
- `chunks(id, document_id FK CASCADE, chunk_index, content, content_hash, token_count, parent_id, metadata JSONB,
  embedding vector(768), created_at)` with unique `(document_id, chunk_index)` and HNSW cosine index.
- Elasticsearch index `rag_chunks`: IK analyzers, `chunk_id`/`document_id` keywords, dynamic metadata strings as keywords.
- Chunk IDs are deterministic `uuid5(document_id, index)` and shared across pgvector and Elasticsearch so hybrid RRF
  and dedupe are exact. Re-ingesting a changed document replaces chunks in both stores.

## Ingestion flow

`upload → validate (size, extension, magic bytes) → content-hash idempotency → reader (or multimodal PDF processor)
→ cleaner → splitter → embed (batched) → pgvector + optional ES → status=completed → cache corpus version bump`.

Failures mark the document `failed` with an error message; keyword indexing failures degrade to vector-only and are
recorded as `metadata.keyword_indexed=false`.

## Retrieval and generation

- Presets (`retrieval/pipeline.py`) declare rewrite / multi-query / step-back / decompose / hybrid / multimodal flags.
  `QueryPlanner` turns a question into `(effective_question, queries, use_hybrid)`.
- Parallel query retrieval merges by chunk id keeping the highest score; hybrid uses RRF with per-leg weights.
- `RerankRetriever` recalls `candidate_k` then reranks to `top_k`; on failure or open circuit breaker it returns recall order.
- `build_context` numbers sources `[1..n]` and enforces a character budget; prompts instruct citation-only answers and
  `没有找到相关信息` when context is insufficient. Multimodal mode converts `<image>` tags to Markdown images.
- Cache key = hash(question, mode, top_k, threshold, filters, history, corpus_version). Ingest/delete bumps version.

## Unified ask and degradation matrix

`AskService` routes via `QueryRouter` (VECTOR / GRAPH / RELATIONAL):

| Failure | Behavior |
|---|---|
| rerank upstream error / breaker open | fall back to recall/RRF order |
| Elasticsearch down | hybrid uses vector leg only |
| pgvector leg down | hybrid uses keyword leg only; if both fail → UpstreamError |
| Neo4j / GraphRAG error | fall back to vector RAG with `fallback=true` |
| Text2SQL error | fall back to vector RAG with `fallback=true` |
| Redis cache error | bypass cache transparently |
| embedding / chat / rerank HTTP errors | retry on 429/5xx/transport with exponential backoff, then UpstreamError |
