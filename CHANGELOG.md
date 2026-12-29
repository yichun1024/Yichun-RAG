# Changelog

All notable changes are documented here. This project was built as a sequence of small, tested commits;
each milestone is tagged. Versions follow `0.x` milestones and `1.0.0` for the production-ready release.

## [1.0.0] - 2026-12-29

### Added

**P0 Engineering foundation (v0.1.0)**
- uv-managed project with ruff, mypy, pytest, pre-commit and CI quality gate.
- Pydantic settings, structured JSON logging, unified response envelope, error codes, request-ID middleware, health endpoints.

**P1 Domain and adapters (v0.2.0)**
- Domain models and adapter Protocols; DashScope chat / embedding / rerank / vision client with retries.
- PostgreSQL + pgvector schema via Alembic (HNSW cosine index) and repository; contract and integration test harness.
- Docker Compose stack for pgvector, Elasticsearch + IK, Neo4j, MinIO and Redis.

**P2 Readers and cleaning (v0.3.0)**
- TXT / Markdown / JSON / HTML / PDF / DOCX readers, encoding auto-detection.
- CJK-aware cleaner with paragraph preservation and de-duplication; debug parse/clean endpoints.

**P3 Chunking (v0.4.0)**
- Overlap, recursive, sentence, Markdown-header, parent-child, Word-header and multimodal splitters with golden snapshots.

**P4 MVP (v0.5.0)**
- Ingestion pipeline with content-hash idempotency; document management APIs.
- Vector retriever with threshold/top-k/metadata filters; citation-aware RAG answers and SSE streaming; sample corpus and E2E tests.

**P5 Query understanding (v0.6.0)**
- History-aware rewrite, decomposition, multi-query expansion, step-back prompting and mode-based parallel retrieval.

**P6 Hybrid retrieval and rerank (v0.7.0)**
- Elasticsearch keyword store, dual-write ingestion with retry/recorded degradation, RRF fusion, qwen3-rerank stage and hybrid APIs.

**P7 Composable RAG and routing (v0.8.0)**
- Preset-based query planner (`naive` … `advanced`, `multimodal`), intent router, unified metadata filter DSL and metadata-aware APIs.

**P8 GraphRAG and Text2SQL (v0.9.0)**
- Neo4j adapter with parameterized Cypher, GraphRAG QA, read-only Text2SQL with schema introspection and guard, unified `/ask`.

**P9 Multimodal (v0.9.5)**
- MinIO adapter and file APIs, PDF image extraction + vision descriptions, multimodal splitter/chat rendering.

**P10 Production hardening (v1.0.0)**
- API-key auth, CORS, rate limiting, upload validation.
- Request tracing, access logs, Prometheus metrics.
- Circuit breakers and degradation matrix.
- Redis response cache with corpus-version invalidation.
- Async ingestion jobs with progress and optional Redis job store.
- Offline evaluation harness (HitRate / Recall / MRR, baseline comparison).
- Architecture, API, runbook and ADR documentation; production Dockerfile and release compose profiles.
