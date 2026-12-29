import httpx
import pytest
import respx
from httpx import Response

from rag_service.core.exceptions import UpstreamError
from rag_service.domain.models import ChatMessage
from rag_service.infrastructure.llm import DashScopeClient

BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
NATIVE = "https://dashscope.aliyuncs.com/api/v1"


def make_client(**kwargs) -> DashScopeClient:
    defaults = dict(
        api_key="test-key",
        base_url=BASE,
        native_base_url=NATIVE,
        embedding_dim=3,
        embed_batch_size=2,
        max_retries=2,
        retry_backoff=0,
    )
    defaults.update(kwargs)
    return DashScopeClient(**defaults)


def test_requires_api_key():
    with pytest.raises(ValueError):
        DashScopeClient(api_key="")


@respx.mock
async def test_chat_success():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=Response(200, json={"choices": [{"message": {"content": "hi"}}], "usage": {"total_tokens": 7}})
    )
    client = make_client()
    result = await client.chat([ChatMessage(role="user", content="hello")])
    assert result.content == "hi"
    assert result.usage == {"total_tokens": 7}
    body = respx.calls[0].request.read().decode()
    assert "hello" in body and "qwen-plus" in body
    await client.close()


@respx.mock
async def test_chat_retries_then_succeeds():
    route = respx.post(f"{BASE}/chat/completions").mock(
        side_effect=[
            Response(500, text="oops"),
            Response(200, json={"choices": [{"message": {"content": "recovered"}}]}),
        ]
    )
    client = make_client()
    result = await client.chat([ChatMessage(role="user", content="hello")])
    assert result.content == "recovered"
    assert route.call_count == 2
    await client.close()


@respx.mock
async def test_chat_failure_raises_upstream_error():
    respx.post(f"{BASE}/chat/completions").mock(return_value=Response(400, text="bad request"))
    client = make_client()
    with pytest.raises(UpstreamError) as exc_info:
        await client.chat([ChatMessage(role="user", content="hello")])
    assert exc_info.value.details["status"] == 400
    await client.close()


@respx.mock
async def test_embed_batches_and_preserves_order():
    def handler(request: httpx.Request) -> Response:
        import json

        payload = json.loads(request.content)
        items = [
            {"index": i, "embedding": [float(len(text)), float(i), 1.0]} for i, text in enumerate(payload["input"])
        ]
        return Response(200, json={"data": list(reversed(items))})

    route = respx.post(f"{BASE}/embeddings").mock(side_effect=handler)
    client = make_client()
    vectors = await client.embed(["a", "bb", "ccc"])
    assert len(vectors) == 3
    assert vectors[0] == [1.0, 0.0, 1.0]
    assert vectors[1] == [2.0, 1.0, 1.0]
    assert vectors[2] == [3.0, 0.0, 1.0]
    assert route.call_count == 2
    await client.close()


@respx.mock
async def test_rerank_parses_and_sorts():
    respx.post(f"{NATIVE}/services/rerank/text-rerank/text-rerank").mock(
        return_value=Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.2},
                    ]
                }
            },
        )
    )
    client = make_client()
    ranked = await client.rerank("q", ["doc-a", "doc-b"], top_n=2)
    assert ranked == [(1, 0.9), (0, 0.2)]
    await client.close()


@respx.mock
async def test_describe_sends_data_url():
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=Response(200, json={"choices": [{"message": {"content": "a cat"}}]})
    )
    client = make_client()
    text = await client.describe(b"PNGDATA", "describe")
    assert text == "a cat"
    body = route.calls[0].request.read().decode()
    assert "data:image/png;base64" in body
    assert "qwen3-vl-plus" in body
    await client.close()


@respx.mock
async def test_stream_chat_yields_tokens():
    sse = (
        'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(f"{BASE}/chat/completions").mock(return_value=Response(200, text=sse))
    client = make_client()
    tokens = [token async for token in client.stream_chat([ChatMessage(role="user", content="hi")])]
    assert tokens == ["你", "好"]
    await client.close()
