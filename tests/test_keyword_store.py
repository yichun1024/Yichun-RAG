from rag_service.domain.models import Chunk
from rag_service.infrastructure.keyword import ElasticsearchKeywordStore, build_es_filters


class FakeIndices:
    def __init__(self, exists: bool = False) -> None:
        self.exists_value = exists
        self.created: dict | None = None

    async def exists(self, index: str) -> bool:
        return self.exists_value

    async def create(self, index: str, **kwargs) -> dict:
        self.created = {"index": index, **kwargs}
        self.exists_value = True
        return {"acknowledged": True}


class FakeElasticsearch:
    def __init__(self, exists: bool = False) -> None:
        self.indices = FakeIndices(exists=exists)
        self.search_calls: list[dict] = []
        self.delete_calls: list[dict] = []
        self.search_response: dict = {"hits": {"hits": []}}
        self.closed = False

    async def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return self.search_response

    async def delete_by_query(self, **kwargs):
        self.delete_calls.append(kwargs)
        return {"deleted": 2}

    async def close(self):
        self.closed = True


def test_build_es_filters():
    clauses = build_es_filters(
        {"document_id": "d1", "file_name": "a.md", "tags": ["hr", "policy"], "doc_type": "pdf", "empty": None}
    )
    assert {"term": {"document_id": "d1"}} in clauses
    assert {"term": {"metadata.file_name": "a.md"}} in clauses
    assert {"term": {"metadata.tags": "hr"}} in clauses
    assert {"term": {"metadata.tags": "policy"}} in clauses
    assert {"term": {"metadata.doc_type": "pdf"}} in clauses
    assert len(clauses) == 5
    assert build_es_filters(None) == []


async def test_ensure_index_creates_only_when_missing():
    fake = FakeElasticsearch(exists=False)
    store = ElasticsearchKeywordStore(url="http://unused", client=fake)  # type: ignore[arg-type]
    await store.ensure_index()
    assert fake.indices.created is not None
    assert fake.indices.created["mappings"]["properties"]["content"]["analyzer"] == "ik_max"
    created = fake.indices.created
    await store.ensure_index()
    assert fake.indices.created is created


async def test_index_chunks_builds_bulk_actions(monkeypatch):
    fake = FakeElasticsearch()
    store = ElasticsearchKeywordStore(url="http://unused", client=fake)  # type: ignore[arg-type]
    captured: dict = {}

    async def fake_async_bulk(client, actions, refresh=None):
        captured["client"] = client
        captured["actions"] = list(actions)
        captured["refresh"] = refresh
        return (len(captured["actions"]), [])

    monkeypatch.setattr("rag_service.infrastructure.keyword.helpers.async_bulk", fake_async_bulk)
    chunk = Chunk(
        id="c1",
        document_id="d1",
        chunk_index=0,
        text="年假制度",
        content_hash="h",
        metadata={"file_name": "hr.md"},
    )
    await store.index_chunks([chunk])
    assert captured["client"] is fake
    assert captured["refresh"] == "wait_for"
    action = captured["actions"][0]
    assert action["_index"] == "rag_chunks"
    assert action["_id"] == "c1"
    assert action["_source"]["content"] == "年假制度"
    assert action["_source"]["metadata"] == {"file_name": "hr.md"}


async def test_search_parses_hits_and_applies_filters():
    fake = FakeElasticsearch()
    fake.search_response = {
        "hits": {
            "hits": [
                {
                    "_id": "c1",
                    "_score": 3.5,
                    "_source": {
                        "chunk_id": "c1",
                        "document_id": "d1",
                        "chunk_index": 2,
                        "content": "年假五天",
                        "metadata": {"file_name": "hr.md"},
                    },
                }
            ]
        }
    }
    store = ElasticsearchKeywordStore(url="http://unused", client=fake)  # type: ignore[arg-type]
    hits = await store.search("年假", top_k=4, filters={"file_name": "hr.md"})
    assert len(hits) == 1
    assert hits[0].id == "c1"
    assert hits[0].score == 3.5
    assert hits[0].source == "keyword"
    assert hits[0].metadata["file_name"] == "hr.md"
    call = fake.search_calls[0]
    assert call["size"] == 4
    bool_query = call["query"]["bool"]
    assert bool_query["must"][0]["match"]["content"]["query"] == "年假"
    assert {"term": {"metadata.file_name": "hr.md"}} in bool_query["filter"]


async def test_search_empty_query_and_delete_document():
    fake = FakeElasticsearch()
    store = ElasticsearchKeywordStore(url="http://unused", client=fake)  # type: ignore[arg-type]
    assert await store.search("   ") == []
    assert fake.search_calls == []
    assert await store.delete_document("d1") == 2
    assert fake.delete_calls[0]["query"] == {"term": {"document_id": "d1"}}
    assert fake.delete_calls[0]["refresh"] is True
