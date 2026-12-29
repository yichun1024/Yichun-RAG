from rag_service.domain.models import AnswerResult, SourceRef
from rag_service.generation.ask_service import AskService
from rag_service.generation.graphrag import GraphAnswer
from rag_service.generation.text2sql import Text2SqlResult
from rag_service.retrieval.router import QueryRoute


class FakeRouter:
    def __init__(self, route: QueryRoute):
        self.route_value = route
        self.calls: list[str] = []

    async def route(self, question: str) -> QueryRoute:
        self.calls.append(question)
        return self.route_value


class FakeRag:
    def __init__(self):
        self.calls: list[dict] = []

    async def answer(self, question: str, **kwargs):
        self.calls.append({"question": question, **kwargs})
        return AnswerResult(
            answer="向量回答 [1]",
            sources=[SourceRef(index=1, chunk_id="c1", file_name="a.md")],
            mode=kwargs.get("mode", "naive"),
            usage={"total_tokens": 5},
        )


class FakeGraph:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls: list[str] = []

    async def answer_question(self, question: str) -> GraphAnswer:
        self.calls.append(question)
        if self.error:
            raise self.error
        return GraphAnswer(movie_name=question, answer="图谱回答", context="导演是张艺谋")


class FakeSql:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls: list[str] = []

    async def answer(self, question: str) -> Text2SqlResult:
        self.calls.append(question)
        if self.error:
            raise self.error
        return Text2SqlResult(sql="SELECT count(*) FROM staff\nLIMIT 100", columns=["count"], rows=[[12]])


async def test_ask_routes_vector_question_to_rag():
    rag = FakeRag()
    service = AskService(
        query_router=FakeRouter(QueryRoute.VECTOR),
        rag_service=rag,
        graph_rag_service=FakeGraph(),
        text2sql_service=FakeSql(),
    )
    result = await service.ask("年假有几天", mode="rewrite", top_k=3)
    assert result.route == "VECTOR"
    assert result.answer == "向量回答 [1]"
    assert result.sources[0].file_name == "a.md"
    assert result.fallback is False
    assert rag.calls[0]["mode"] == "rewrite"
    assert rag.calls[0]["top_k"] == 3


async def test_ask_routes_graph_question():
    graph = FakeGraph()
    service = AskService(query_router=FakeRouter(QueryRoute.GRAPH), rag_service=FakeRag(), graph_rag_service=graph)
    result = await service.ask("英雄的导演还执导过哪些电影")
    assert result.route == "GRAPH"
    assert result.answer == "图谱回答"
    assert result.graph_context == "导演是张艺谋"
    assert graph.calls == ["英雄的导演还执导过哪些电影"]


async def test_ask_routes_relational_question():
    sql = FakeSql()
    rag = FakeRag()
    service = AskService(query_router=FakeRouter(QueryRoute.RELATIONAL), rag_service=rag, text2sql_service=sql)
    result = await service.ask("员工一共有多少人")
    assert result.route == "RELATIONAL"
    assert result.sql_result == {"sql": "SELECT count(*) FROM staff\nLIMIT 100", "columns": ["count"], "rows": [[12]]}
    assert "1" in result.answer
    assert rag.calls == []


async def test_ask_falls_back_to_vector_when_graph_fails():
    rag = FakeRag()
    service = AskService(
        query_router=FakeRouter(QueryRoute.GRAPH),
        rag_service=rag,
        graph_rag_service=FakeGraph(error=RuntimeError("neo4j down")),
    )
    result = await service.ask("英雄的导演是谁", mode="hybrid")
    assert result.route == "VECTOR"
    assert result.fallback is True
    assert result.answer == "向量回答 [1]"
    assert rag.calls[0]["mode"] == "hybrid"


async def test_ask_falls_back_to_vector_when_sql_fails():
    rag = FakeRag()
    service = AskService(
        query_router=FakeRouter(QueryRoute.RELATIONAL),
        rag_service=rag,
        text2sql_service=FakeSql(error=ValueError("bad sql")),
    )
    result = await service.ask("统计一下")
    assert result.fallback is True
    assert result.route == "VECTOR"
    assert rag.calls
