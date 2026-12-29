"""Helpers to assemble an app container backed by in-memory fakes."""

from rag_service.core.config import Settings
from rag_service.core.container import Container
from rag_service.generation.rag import RagService
from rag_service.infrastructure.jobs import JobManager
from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.hybrid import HybridRetriever
from rag_service.retrieval.router import QueryRouter
from rag_service.retrieval.vector import VectorRetriever
from tests.fakes import FakeChatModel, FakeKeywordStore, HashEmbedder, InMemoryRepository


def fake_container(
    settings: Settings | None = None,
    *,
    with_ingestion: bool = True,
    with_chat: bool = False,
    with_keyword: bool = False,
    llm=None,
    graph_store=None,
    object_storage=None,
    cache=None,
) -> Container:
    settings = settings or Settings()
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    keyword_store = FakeKeywordStore() if with_keyword else None
    ingestion = None
    if with_ingestion:
        ingestion = IngestionService(
            repository=repository,
            embedder=embedder,
            keyword_store=keyword_store,
            splitter="overlap",
            chunk_size=60,
            chunk_overlap=10,
            cache=cache,
        )
    job_manager = JobManager(ingestion=ingestion) if ingestion is not None else None
    llm = llm if llm is not None else (FakeChatModel() if with_chat else None)
    retriever = VectorRetriever(embedder=embedder, vector_store=repository)
    hybrid = None
    if keyword_store is not None:
        hybrid = HybridRetriever(
            embedder=embedder,
            vector_store=repository,
            keyword_store=keyword_store,
            top_k=settings.rag_top_k,
            threshold=settings.rag_threshold,
            candidate_k=settings.rag_candidate_k,
        )
    rag_service = RagService(retriever=retriever, chat_model=llm, hybrid_retriever=hybrid) if llm is not None else None
    query_router = QueryRouter(llm) if llm is not None else None
    graph_rag_service = None
    if graph_store is not None and llm is not None:
        from rag_service.generation.graphrag import GraphRagService

        graph_rag_service = GraphRagService(graph_store=graph_store, chat_model=llm)
    ask_service = None
    if llm is not None and rag_service is not None:
        from rag_service.generation.ask_service import AskService

        ask_service = AskService(
            query_router=query_router,
            rag_service=rag_service,
            graph_rag_service=graph_rag_service,
        )
    return Container(
        settings=settings,
        database=None,
        repository=repository,
        llm=llm,  # type: ignore[arg-type]
        ingestion=ingestion,
        job_manager=job_manager,
        keyword_store=keyword_store,
        object_storage=object_storage,
        cache=cache,
        vector_retriever=retriever,
        hybrid_retriever=hybrid,
        query_router=query_router,
        graph_store=graph_store,
        graph_rag_service=graph_rag_service,
        ask_service=ask_service,
        rag_service=rag_service,
    )
