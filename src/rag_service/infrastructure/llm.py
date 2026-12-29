"""DashScope adapters: chat, embedding, rerank and vision via OpenAI-compatible and native APIs."""

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from rag_service.core.exceptions import UpstreamError
from rag_service.core.logging import get_logger
from rag_service.domain.models import ChatMessage, ChatResult

logger = get_logger("rag_service.llm")

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class DashScopeClient:
    """Thin async client for DashScope.

    - chat / embeddings / vision: OpenAI-compatible endpoint (`dashscope_base_url`)
    - rerank: native DashScope endpoint (`dashscope_native_base_url`)
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        native_base_url: str = "https://dashscope.aliyuncs.com/api/v1",
        chat_model: str = "qwen-plus",
        vision_model: str = "qwen3-vl-plus",
        embedding_model: str = "text-embedding-v4",
        embedding_dim: int = 768,
        embed_batch_size: int = 10,
        rerank_model: str = "qwen3-rerank",
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 0.5,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is required to create DashScopeClient")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.native_base_url = native_base_url.rstrip("/")
        self.chat_model = chat_model
        self.vision_model = vision_model
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.embed_batch_size = max(1, embed_batch_size)
        self.rerank_model = rerank_model
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_backoff = retry_backoff
        self._client = client or httpx.AsyncClient()
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    async def _post_json(self, url: str, payload: dict[str, Any], *, retry: bool = True) -> dict[str, Any]:
        attempts = self.max_retries if retry else 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = await self._client.post(url, json=payload, headers=self._headers(), timeout=self.timeout)
                if response.status_code < 400:
                    data: dict[str, Any] = response.json()
                    return data
                if response.status_code in RETRYABLE_STATUS and attempt < attempts - 1:
                    await asyncio.sleep(self.retry_backoff * (2**attempt))
                    continue
                raise UpstreamError(
                    "DashScope request failed",
                    details={"status": response.status_code, "body": response.text[:500], "url": url},
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < attempts - 1:
                    await asyncio.sleep(self.retry_backoff * (2**attempt))
                    continue
                raise UpstreamError("DashScope request failed", details={"error": str(exc), "url": url}) from exc
        raise UpstreamError("DashScope request failed", details={"error": str(last_error), "url": url})

    @staticmethod
    def _content_from_message(message: dict[str, Any] | None) -> str:
        content = (message or {}).get("content") or ""
        if isinstance(content, list):
            parts = [part.get("text", "") for part in content if isinstance(part, dict)]
            return "".join(parts)
        return str(content)

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        top_p: float = 0.8,
        max_tokens: int | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model or self.chat_model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
            "top_p": top_p,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        data = await self._post_json(f"{self.base_url}/chat/completions", payload)
        choices = data.get("choices") or []
        content = self._content_from_message(choices[0].get("message") if choices else None)
        usage = data.get("usage") or {}
        logger.info("llm_chat", model=payload["model"], usage=usage, chars=len(content))
        return ChatResult(content=content, usage=usage, model=payload["model"])

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        top_p: float = 0.8,
    ) -> AsyncIterator[str]:
        payload = {
            "model": model or self.chat_model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
            "top_p": top_p,
            "stream": True,
        }
        url = f"{self.base_url}/chat/completions"
        async with self._client.stream(
            "POST", url, json=payload, headers=self._headers(), timeout=self.timeout
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", "ignore")[:500]
                raise UpstreamError(
                    "DashScope streaming request failed",
                    details={"status": response.status_code, "body": body},
                )
            async for line in response.aiter_lines():
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                token = delta.get("content")
                if token:
                    yield str(token)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.embed_batch_size):
            batch = list(texts[start : start + self.embed_batch_size])
            payload = {
                "model": self.embedding_model,
                "input": batch,
                "dimensions": self.embedding_dim,
                "encoding_format": "float",
            }
            data = await self._post_json(f"{self.base_url}/embeddings", payload)
            items = sorted(data.get("data") or [], key=lambda item: item.get("index", 0))
            if len(items) != len(batch):
                raise UpstreamError(
                    "Unexpected embedding response",
                    details={"expected": len(batch), "got": len(items)},
                )
            vectors.extend([list(map(float, item.get("embedding") or [])) for item in items])
        return vectors

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        payload = {
            "model": self.rerank_model,
            "input": {"query": query, "documents": list(documents)},
            "parameters": {"top_n": min(top_n, len(documents)), "return_documents": False},
        }
        url = f"{self.native_base_url}/services/rerank/text-rerank/text-rerank"
        data = await self._post_json(url, payload)
        results = (data.get("output") or {}).get("results") or []
        ranked = [(int(item["index"]), float(item["relevance_score"])) for item in results]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        logger.info("llm_rerank", model=self.rerank_model, candidates=len(documents), returned=len(ranked))
        return ranked

    async def describe(self, image: bytes, prompt: str, *, mime_type: str = "image/png") -> str:
        encoded = base64.b64encode(image).decode("ascii")
        data_url = f"data:{mime_type};base64,{encoded}"
        payload = {
            "model": self.vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0.1,
        }
        data = await self._post_json(f"{self.base_url}/chat/completions", payload)
        choices = data.get("choices") or []
        content = self._content_from_message(choices[0].get("message") if choices else None)
        logger.info("llm_vision", model=self.vision_model, chars=len(content))
        return content
