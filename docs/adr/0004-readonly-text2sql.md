# ADR 0004: Read-only Text2SQL with layered guards

## Context

LLM-generated SQL can contain destructive statements or multiple statements.

## Decision

1. Prompt constraints plus output cleaning (strip code fences/comments).
2. `validate_readonly_sql`: single statement, must start with SELECT/WITH, keyword denylist, forced LIMIT.
3. Execution inside `SET TRANSACTION READ ONLY` with `SET LOCAL statement_timeout`.
4. Runs with the application database role; production should use a read-only role.

## Consequences

- Defense in depth against prompt injection and model mistakes.
- Some legitimate complex queries may be rejected conservatively; callers receive HTTP 400 with a clear message.
