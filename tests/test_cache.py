from rag_service.generation.rag import RagService
from rag_service.infrastructure.cache import InMemoryCache, RedisCache
from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.vector import VectorRetriever
from tests.fakes import FakeChatModel, HashEmbedder, InMemoryRepository

DOC_A = "差旅报销制度：出差报销必须提供发票，报销申请需在十五天内提交。"
DOC_B = "年假制度：入职满一年可享受五天年假，申请需提前三天提交。"


class FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int | None] = {}
        self.closed = False

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, ex=None):
        self.store[key] = value
        self.ttls[key] = ex

    async def incr(self, key):
        value = int(self.store.get(key, "0")) + 1
        self.store[key] = str(value)
        return value

    async def aclose(self):
        self.closed = True


async def test_redis_cache_prefix_ttl_and_versions():
    fake = FakeRedis()
    cache = RedisCache(client=fake, default_ttl=120)
    assert await cache.get("missing") is None
    assert await cache.get_version("corpus") == 0
    await cache.set("abc", "value")
    assert fake.store["rag:cache:abc"] == "value"
    assert fake.ttls["rag:cache:abc"] == 120
    assert await cache.get("abc") == "value"
    assert await cache.bump_version("corpus") == 1
    assert await cache.bump_version("corpus") == 2
    assert await cache.get_version("corpus") == 2
    assert fake.store["rag:version:corpus"] == "2"


async def test_rag_answer_cache_hit_and_invalidation_on_ingest():
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    cache = InMemoryCache()
    ingestion = IngestionService(repository=repository, embedder=embedder, chunk_size=40, chunk_overlap=5, cache=cache)
    await ingestion.ingest_bytes(DOC_A.encode(), "expense.md")
    chat = FakeChatModel(answer="需要发票 [1]")
    rag = RagService(
        retriever=VectorRetriever(embedder=embedder, vector_store=repository),
        chat_model=chat,
        top_k=3,
        threshold=0.05,
        cache=cache,
    )
    first = await rag.answer("报销需要提供什么？")
    second = await rag.answer("报销需要提供什么？")
    assert first.answer == second.answer
    assert len(chat.calls) == 1
    assert len(cache.values) == 1

    # Different mode => different cache key
    await rag.answer("报销需要提供什么？", mode="rewrite")
    assert len(chat.calls) == 2

    # Ingest bumps corpus version => old entries are no longer used
    await ingestion.ingest_bytes(DOC_B.encode(), "leave.md")
    await rag.answer("报销需要提供什么？")
    assert len(chat.calls) == 3


class BrokenCache:
    async def get(self, key):
        raise RuntimeError("redis down")

    async def set(self, key, value, *, ttl=None):
        raise RuntimeError("redis down")

    async def get_version(self, namespace):
        raise RuntimeError("redis down")

    async def bump_version(self, namespace):
        raise RuntimeError("redis down")

    async def close(self):
        return None


async def test_cache_failure_is_transparent():
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    cache = BrokenCache()
    ingestion = IngestionService(repository=repository, embedder=embedder, chunk_size=40, chunk_overlap=5, cache=cache)
    result = await ingestion.ingest_bytes(DOC_A.encode(), "expense.md")
    assert result.chunk_count >= 1
    chat = FakeChatModel()
    rag = RagService(
        retriever=VectorRetriever(embedder=embedder, vector_store=repository),
        chat_model=chat,
        threshold=0.05,
        cache=cache,
    )
    answer = await rag.answer("报销")
    assert answer.sources
    assert len(chat.calls) == 1
