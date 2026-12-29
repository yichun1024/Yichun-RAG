"""Document readers package."""

from rag_service.ingestion.readers.registry import ReaderRegistry, default_registry

__all__ = ["ReaderRegistry", "default_registry"]
