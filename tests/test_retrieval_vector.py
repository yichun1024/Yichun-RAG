from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.vector import VectorRetriever
from tests.fakes import HashEmbedder, InMemoryRepository

DOC_A = "差旅报销制度：员工出差产生的交通费和住宿费可以报销，报销时必须提供发票。报销申请需在出差结束后十五天内提交。"
DOC_B = "年假制度：员工入职满一年可享受五天年假，满十年可享受十天年假。年假申请需要提前三天在系统中提交。"


async def make_retriever() -> VectorRetriever:
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    service = IngestionService(repository=repository, embedder=embedder, chunk_size=80, chunk_overlap=10)
    await service.ingest_bytes(DOC_A.encode(), "expense.md")
    await service.ingest_bytes(DOC_B.encode(), "leave.md")
    return VectorRetriever(embedder=embedder, vector_store=repository)


async def test_vector_retrieval_ranks_relevant_chunk_first():
    retriever = await make_retriever()
    hits = await retriever.retrieve("报销需要提供发票吗", top_k=5, threshold=0.1)
    assert hits
    assert hits[0].metadata["file_name"] == "expense.md"
    assert "发票" in hits[0].text
    assert hits[0].score >= hits[-1].score
    assert all(hit.source == "vector" for hit in hits)


async def test_vector_retrieval_threshold_and_top_k():
    retriever = await make_retriever()
    loose = await retriever.retrieve("年假怎么申请", top_k=10, threshold=0.05)
    assert len(loose) == 2
    narrow = await retriever.retrieve("年假怎么申请", top_k=1, threshold=0.05)
    assert len(narrow) == 1
    strict = await retriever.retrieve("年假怎么申请", top_k=10, threshold=0.999)
    assert strict == []


async def test_vector_retrieval_metadata_filters():
    retriever = await make_retriever()
    hits = await retriever.retrieve("制度", top_k=10, threshold=0.0, filters={"file_name": "leave.md"})
    assert hits
    assert all(hit.metadata["file_name"] == "leave.md" for hit in hits)
    none = await retriever.retrieve("制度", top_k=10, threshold=0.0, filters={"file_name": "nope.md"})
    assert none == []


async def test_vector_retrieval_empty_query():
    retriever = await make_retriever()
    assert await retriever.retrieve("   ") == []
