# ADR 0002: Shared deterministic chunk IDs for dual-write consistency

## Context

Hybrid retrieval fuses vector and keyword results. Matching by metadata is fragile when IDs differ between stores.

## Decision

Generate `chunk_id = uuid5(document_id, chunk_index)` before writing. The same ID is the pgvector primary key and the
Elasticsearch `_id` / `chunk_id`, and is returned by both retrievers. RRF and dedupe merge by this ID.

## Consequences

- Re-ingestion replaces chunks deterministically in both stores.
- Keyword indexing failure is recorded in document metadata; a later re-ingest repairs it.
- Elasticsearch deletion uses `delete_by_query` on `document_id` as a safety net.
