"""Application container: lazily wires concrete adapters and services from settings."""

from dataclasses import dataclass
from typing import Any

from rag_service.core.config import Settings
from rag_service.core.exceptions import ServiceUnavailableError
from rag_service.generation.ask_service import AskService
from rag_service.generation.graphrag import GraphRagService
from rag_service.generation.rag import RagService
from rag_service.generation.text2sql import Text2SqlService
from rag_service.infrastructure.cache import RedisCache
from rag_service.infrastructure.db.repository import PostgresRepository
from rag_service.infrastructure.db.session import Database
from rag_service.infrastructure.graph import Neo4jGraphStore
from rag_service.infrastructure.jobs import JobManager, RedisJobStore
from rag_service.infrastructure.keyword import ElasticsearchKeywordStore
from rag_service.infrastructure.llm import DashScopeClient
from rag_service.infrastructure.storage import MinioObjectStorage
from rag_service.ingestion.multimodal import PdfMultimodalProcessor
from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.hybrid import HybridRetriever
from rag_service.retrieval.rerank import RerankRetriever
from rag_service.retrieval.router import QueryRouter
from rag_service.retrieval.vector import VectorRetriever


@dataclass
class Container:
    settings: Settings
    database: Database | None = None
    repository: Any = None
    llm: DashScopeClient | None = None
    ingestion: IngestionService | None = None
    object_storage: Any = None
    vector_retriever: Any = None
    hybrid_retriever: Any = None
    rerank_retriever: Any = None
    query_router: Any = None
    graph_rag_service: Any = None
    text2sql_service: Any = None
    ask_service: Any = None
    rag_service: Any = None
    keyword_store: Any = None
    graph_store: Any = None
    cache: Any = None
    job_manager: Any = None
    extra: dict[str, Any] | None = None

    def require_llm(self) -> DashScopeClient:
        if self.llm is None:
            raise ServiceUnavailableError("LLM is not configured: set DASHSCOPE_API_KEY")
        return self.llm

    def require_ingestion(self) -> IngestionService:
        if self.ingestion is None:
            raise ServiceUnavailableError("Ingestion service is not configured: set DASHSCOPE_API_KEY")
        return self.ingestion

    def require_rag(self) -> Any:
        if self.rag_service is None:
            raise ServiceUnavailableError("RAG service is not configured: set DASHSCOPE_API_KEY")
        return self.rag_service

    def require_retriever(self) -> Any:
        if self.vector_retriever is None:
            raise ServiceUnavailableError("Retriever is not configured: set DASHSCOPE_API_KEY")
        return self.vector_retriever

    def require_repository(self) -> Any:
        if self.repository is None:
            raise ServiceUnavailableError("Repository is not configured")
        return self.repository

    async def close(self) -> None:
        if self.llm is not None and hasattr(self.llm, "close"):
            await self.llm.close()
        if self.job_manager is not None and hasattr(self.job_manager, "shutdown"):
            await self.job_manager.shutdown()
        if self.cache is not None and hasattr(self.cache, "close"):
            await self.cache.close()
        if self.keyword_store is not None and hasattr(self.keyword_store, "close"):
            await self.keyword_store.close()
        if self.graph_store is not None and hasattr(self.graph_store, "close"):
            await self.graph_store.close()
        if self.database is not None:
            await self.database.dispose()


def build_container(settings: Settings) -> Container:
    database = Database(settings.database_url)
    repository = PostgresRepository(database)
    llm: DashScopeClient | None = None
    if settings.dashscope_api_key:
        llm = DashScopeClient(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            native_base_url=settings.dashscope_native_base_url,
            chat_model=settings.llm_model,
            vision_model=settings.vision_model,
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
            embed_batch_size=settings.embedding_batch_size,
            rerank_model=settings.rerank_model,
            timeout=settings.llm_timeout,
            max_retries=settings.max_retries,
        )
    ingestion: IngestionService | None = None
    job_manager: JobManager | None = None
    keyword_store: ElasticsearchKeywordStore | None = None
    cache: RedisCache | None = (
        RedisCache(url=settings.redis_url, default_ttl=settings.cache_ttl_seconds) if settings.cache_enabled else None
    )
    object_storage: MinioObjectStorage | None = MinioObjectStorage(
        endpoint=settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        bucket=settings.minio_bucket,
        secure=settings.minio_secure,
    )
    vector_retriever: VectorRetriever | None = None
    hybrid_retriever: HybridRetriever | None = None
    rerank_retriever: RerankRetriever | None = None
    query_router: QueryRouter | None = None
    graph_store: Neo4jGraphStore | None = None
    graph_rag_service: GraphRagService | None = None
    text2sql_service: Text2SqlService | None = None
    ask_service: AskService | None = None
    rag_service: RagService | None = None
    if llm is not None:
        if settings.keyword_enabled:
            keyword_store = ElasticsearchKeywordStore(url=settings.elasticsearch_url, index_name=settings.es_index)
        multimodal_processor = None
        if settings.multimodal_pdf_enabled:
            multimodal_processor = PdfMultimodalProcessor(vision_model=llm, object_storage=object_storage)
        ingestion = IngestionService(
            repository=repository,
            embedder=llm,
            keyword_store=keyword_store,
            splitter=settings.rag_splitter,
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
            multimodal_processor=multimodal_processor,
            cache=cache,
        )
        job_store = RedisJobStore(url=settings.redis_url) if settings.cache_enabled else None
        job_manager = JobManager(ingestion=ingestion, store=job_store)
        vector_retriever = VectorRetriever(embedder=llm, vector_store=repository)
        query_router = QueryRouter(llm)
        graph_store = Neo4jGraphStore(
            uri=settings.neo4j_uri, user=settings.neo4j_user, password=settings.neo4j_password
        )
        graph_rag_service = GraphRagService(graph_store=graph_store, chat_model=llm)
        text2sql_service = Text2SqlService(chat_model=llm, database=database)
        if keyword_store is not None:
            hybrid_retriever = HybridRetriever(
                embedder=llm,
                vector_store=repository,
                keyword_store=keyword_store,
                top_k=settings.rag_top_k,
                threshold=settings.rag_threshold,
                candidate_k=settings.rag_candidate_k,
            )
        base_retriever = hybrid_retriever or vector_retriever
        rerank_retriever = RerankRetriever(
            base_retriever=base_retriever,
            reranker=llm,
            top_k=settings.rag_top_k,
            candidate_k=settings.rag_candidate_k,
            enabled=settings.rag_rerank_enabled,
        )
        rag_service = RagService(
            retriever=rerank_retriever,
            chat_model=llm,
            top_k=settings.rag_top_k,
            threshold=settings.rag_threshold,
            max_context_chars=settings.rag_max_context_chars,
            max_history_turns=settings.rag_max_history_turns,
            hybrid_retriever=hybrid_retriever,
            cache=cache,
            cache_ttl=settings.cache_ttl_seconds,
            citation_enabled=settings.rag_citation_enabled,
        )
        ask_service = AskService(
            query_router=query_router,
            rag_service=rag_service,
            graph_rag_service=graph_rag_service,
            text2sql_service=text2sql_service,
        )
    return Container(
        settings=settings,
        database=database,
        repository=repository,
        llm=llm,
        ingestion=ingestion,
        job_manager=job_manager,
        keyword_store=keyword_store,
        object_storage=object_storage,
        cache=cache,
        vector_retriever=vector_retriever,
        hybrid_retriever=hybrid_retriever,
        rerank_retriever=rerank_retriever,
        query_router=query_router,
        graph_store=graph_store,
        graph_rag_service=graph_rag_service,
        text2sql_service=text2sql_service,
        ask_service=ask_service,
        rag_service=rag_service,
    )
