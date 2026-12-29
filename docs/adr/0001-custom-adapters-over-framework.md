# ADR 0001: Custom adapters over a RAG framework

## Context

The legacy Java module had highly customized ingestion, splitter, routing, hybrid retrieval and lab behaviours.
Frameworks such as LangChain/LlamaIndex would hide control flow and complicate deterministic tests.

## Decision

Implement thin adapters behind Protocols in `domain/ports.py` and wire them in `core/container.py`.
DashScope is accessed directly over HTTP; pgvector, Elasticsearch, Neo4j and MinIO use official SDKs.

## Consequences

- Full control over prompts, degradation and caching; tests replace ports with in-memory fakes.
- More first-party code to maintain, offset by small adapter surfaces and golden snapshot tests.
