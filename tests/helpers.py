"""Helpers to assemble an app container backed by in-memory fakes."""

from rag_service.core.config import Settings
from rag_service.core.container import Container
from rag_service.generation.rag import RagService
from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.vector import VectorRetriever
from tests.fakes import FakeChatModel, HashEmbedder, InMemoryRepository


def fake_container(
    settings: Settings | None = None, *, with_ingestion: bool = True, with_chat: bool = False
) -> Container:
    settings = settings or Settings()
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    ingestion = None
    if with_ingestion:
        ingestion = IngestionService(
            repository=repository,
            embedder=embedder,
            splitter="overlap",
            chunk_size=60,
            chunk_overlap=10,
        )
    llm = FakeChatModel() if with_chat else None
    retriever = VectorRetriever(embedder=embedder, vector_store=repository)
    rag_service = RagService(retriever=retriever, chat_model=llm) if llm is not None else None
    return Container(
        settings=settings,
        database=None,
        repository=repository,
        llm=llm,  # type: ignore[arg-type]
        ingestion=ingestion,
        vector_retriever=retriever,
        rag_service=rag_service,
    )
