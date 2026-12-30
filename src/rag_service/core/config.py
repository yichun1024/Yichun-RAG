"""Application settings loaded from environment variables and optional .env."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Yichun-RAG"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False
    log_level: str = "INFO"
    log_json: bool = True
    api_prefix: str = "/api/v1"
    api_keys: str = Field(default="", description="Comma separated API keys; empty disables auth")
    cors_origins: str = "*"
    rate_limit_rpm: int = 120
    max_upload_mb: int = 20
    max_batch_files: int = 20
    health_timeout_seconds: float = 1.0

    # DashScope / LLM
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    dashscope_native_base_url: str = "https://dashscope.aliyuncs.com/api/v1"
    llm_model: str = "qwen-plus"
    vision_model: str = "qwen3-vl-plus"
    embedding_model: str = "text-embedding-v4"
    embedding_dim: int = 768
    embedding_batch_size: int = 10
    rerank_model: str = "qwen3-rerank"
    llm_timeout: float = 60.0
    max_retries: int = 3

    # PostgreSQL + pgvector
    database_url: str = "postgresql+asyncpg://pgvector:pgvector@localhost:5433/rag_test"

    # Elasticsearch
    elasticsearch_url: str = "http://localhost:9200"
    es_index: str = "rag_chunks"
    keyword_enabled: bool = False

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "neo4j"

    # MinIO
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "rag-files"
    minio_secure: bool = False

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    cache_enabled: bool = False
    cache_ttl_seconds: int = 3600

    # RAG defaults
    rag_top_k: int = 5
    rag_candidate_k: int = 20
    rag_threshold: float = 0.35
    rag_chunk_size: int = 500
    rag_chunk_overlap: int = 50
    rag_splitter: str = "overlap"
    rag_rerank_enabled: bool = True
    multimodal_pdf_enabled: bool = False
    rag_citation_enabled: bool = True
    rag_max_context_chars: int = 8000
    rag_max_history_turns: int = 6
    debug_endpoints: bool = False

    @property
    def api_key_list(self) -> list[str]:
        return [key.strip() for key in self.api_keys.split(",") if key.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
