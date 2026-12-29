# ADR 0003: Graceful degradation with circuit breakers

## Context

Answer quality must degrade rather than fail when a single dependency (rerank, ES, Neo4j, SQL, Redis) is unhealthy.

## Decision

- Each external leg has bounded timeouts and retries (DashScope client).
- Circuit breakers open after consecutive failures for rerank and store legs, then allow a single half-open trial.
- Hybrid retrieval accepts a single healthy leg.
- Unified `/ask` falls back to vector RAG when graph or SQL fails and marks `fallback=true`.

## Consequences

- Requests stay available and observable via `fallback`, structured logs and Prometheus metrics.
- A fallback answer may be less precise than a fully healthy pipeline; evaluation runs should be repeated after recovery.
