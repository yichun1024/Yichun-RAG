from rag_service.infrastructure.graph import Neo4jGraphStore, format_movie_context


class FakeResult:
    def __init__(self, record=None):
        self.record = record
        self.consumed = False

    async def single(self):
        return self.record

    async def consume(self):
        self.consumed = True
        return self


class FakeSession:
    def __init__(self, driver):
        self.driver = driver

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def run(self, cypher, **params):
        self.driver.calls.append({"cypher": cypher, "params": params})
        if "MATCH (d:Director)" in cypher:
            return FakeResult(self.driver.context_record)
        if "RETURN count(m)" in cypher:
            return FakeResult({"count": 5})
        return FakeResult(None)


class FakeDriver:
    def __init__(self, context_record=None):
        self.calls = []
        self.context_record = context_record
        self.closed = False

    def session(self, database="neo4j"):
        return FakeSession(self)

    async def close(self):
        self.closed = True


def test_format_movie_context_variants():
    assert format_movie_context("英雄", 2002, "张艺谋", ["英雄", "影", "十面埋伏"]) == (
        "电影《英雄》（2002）的导演是张艺谋，他还执导过：影、十面埋伏。"
    )
    assert format_movie_context("误杀", None, "陈思诚", ["误杀"]) == "电影《误杀》的导演是陈思诚。"


async def test_init_schema_and_load_demo_are_parameterized():
    driver = FakeDriver()
    store = Neo4jGraphStore(uri="bolt://unused", user="u", password="p", driver=driver)
    await store.init_schema()
    assert any("CREATE CONSTRAINT movie_title" in call["cypher"] for call in driver.calls)
    driver.calls.clear()
    summary = await store.load_demo()
    assert summary == {"movies": 5, "directors": 2}
    write = driver.calls[-1]
    assert write["cypher"].strip().startswith("UNWIND $rows")
    assert write["cypher"].count("MERGE") == 3
    assert write["params"]["rows"][0]["director"] == "张艺谋"
    assert "十面埋伏" not in write["cypher"]
    await store.close()
    assert driver.closed is False  # injected driver is owned by caller


async def test_get_director_movies_context():
    record = {"director": "张艺谋", "movie": "英雄", "year": 2002, "filmography": ["英雄", "影", "十面埋伏"]}
    driver = FakeDriver(context_record=record)
    store = Neo4jGraphStore(uri="bolt://unused", user="u", password="p", driver=driver)
    context = await store.get_director_movies_context("英雄")
    assert "张艺谋" in context
    assert "影、十面埋伏" in context
    call = driver.calls[0]
    assert call["params"] == {"title": "英雄"}
    assert "$title" in call["cypher"]
    assert "英雄" not in call["cypher"]

    driver.context_record = None
    assert await store.get_director_movies_context("不存在的电影") == ""
    assert await store.get_director_movies_context("   ") == ""
