from __future__ import annotations

import logging
from collections.abc import Sequence
from contextvars import ContextVar
from typing import cast

import httpx
from opentelemetry import trace

from assistant.core.contracts import Usage
from assistant.observability.attributes import (
    embedding_span_attributes,
    provider_from_base_url,
    usage_attributes,
)
from assistant.observability.context import current_context, gateway_metadata
from assistant.observability.cost import response_cost_usd
from assistant.observability.metrics import record_usage

logger = logging.getLogger(__name__)
_EMBED_PURPOSE: ContextVar[str] = ContextVar("assistant_embedding_purpose", default="embedding")


class Embedder:
    """Абстракция над embedding API.

    ``embed_query`` и ``embed_documents`` разделяют префиксы/инструкции,
    которые требуют некоторые модели (например, ``nomic-embed-text`` или E5).
    Для моделей без инструкций префиксы пустые.
    """

    # Заполняется адаптером после вызова API; публичный контракт не меняется.
    last_usage: Usage

    @property
    def signature(self) -> str:
        """Идентификатор пространства эмбеддингов.

        Используется, чтобы понять, что сохранённые векторы построены другой
        моделью (или с другими префиксами) и память нужно переиндексировать.
        """
        return type(self).__name__

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0] if vectors else []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.embed(texts)

    async def aclose(self) -> None:
        """Освобождает сетевые ресурсы. По умолчанию освобождать нечего."""


class OpenAICompatibleEmbedder(Embedder):
    """Embeddings через OpenAI-compatible API (Ollama, OpenAI, и т.д.)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "ollama",
        timeout: float = 60.0,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._client: httpx.AsyncClient | None = None
        self.last_usage = Usage()

    def _http_client(self) -> httpx.AsyncClient:
        """Один клиент на адаптер: соединение со шлюзом переиспользуется.

        Раньше клиент создавался на каждый запрос эмбеддинга и сразу закрывался.
        На Windows закрытие сокета, который прокси Docker уже сбросил, приводило
        к ``ConnectionResetError: WinError 10054`` в callback asyncio.
        """
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                limits=httpx.Limits(max_keepalive_connections=2, keepalive_expiry=30.0),
            )
        return self._client

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    @property
    def signature(self) -> str:
        return (
            f"{self._model}|query_prefix={self._query_prefix!r}|"
            f"document_prefix={self._document_prefix!r}"
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts)

    def _record_usage(self, payload: object, span: trace.Span, headers: httpx.Headers) -> None:
        if not isinstance(payload, dict):
            return
        payload_map = cast(dict[str, object], payload)
        raw_usage_obj = payload_map.get("usage")
        if not isinstance(raw_usage_obj, dict):
            return
        raw_usage = cast(dict[str, object], raw_usage_obj)
        raw_input = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens"))
        raw_output = raw_usage.get("output_tokens", 0)
        self.last_usage = Usage(
            input_tokens=raw_input if isinstance(raw_input, int) else 0,
            output_tokens=raw_output if isinstance(raw_output, int) else 0,
            cost_usd=response_cost_usd(headers),
        )
        provider = provider_from_base_url(self._base_url)
        purpose = _EMBED_PURPOSE.get()
        span.set_attributes(usage_attributes(self.last_usage))
        context = current_context()
        record_usage(
            task_id=context.task_id or "embedding",
            usage=self.last_usage,
            model=self._model,
            provider=provider,
            purpose=purpose,
            source=context.source or "owner",
            interface=context.interface or "cli",
        )

    async def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        purpose = _EMBED_PURPOSE.get()
        tracer = trace.get_tracer(__name__)
        attrs = embedding_span_attributes(
            model=self._model,
            provider=provider_from_base_url(self._base_url),
            purpose=purpose,
        )
        with tracer.start_as_current_span("assistant.embedding", attributes=attrs) as span:
            url = self._base_url + "/v1/embeddings"
            request_payload: dict[str, object] = {"model": self._model, "input": list(texts)}
            metadata = gateway_metadata()
            if metadata:
                request_payload["metadata"] = metadata
            resp = await self._http_client().post(
                url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=request_payload,
            )
            resp.raise_for_status()
            payload: object = resp.json()
            self._record_usage(payload, span, resp.headers)
            payload_map = cast(dict[str, object], payload) if isinstance(payload, dict) else {}
            raw_data = payload_map.get("data", [])

            # OpenAI API returns {"data": [{"index": 0, "embedding": [...]}, ...]}.
            items = cast(list[object], raw_data) if isinstance(raw_data, list) else []
            by_index: dict[int, list[float]] = {}
            ordered: list[list[float]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                entry = cast(dict[str, object], item)
                raw_embedding = entry.get("embedding")
                vector = cast(list[float], raw_embedding) if isinstance(raw_embedding, list) else []
                ordered.append(vector)
                index = entry.get("index")
                if isinstance(index, int):
                    by_index[index] = vector

            if len(by_index) == len(texts):
                results = [by_index[index] for index in range(len(texts))]
            else:
                # Некоторые совместимые API не возвращают index — доверяем порядку.
                results = ordered
                if len(results) != len(texts):
                    logger.warning(
                        "Embedding API вернул %d векторов на %d текстов", len(results), len(texts)
                    )
                    results = (results + [[] for _ in texts])[: len(texts)]

            for text, vector in zip(texts, results, strict=True):
                if not vector:
                    logger.warning("API returned empty embedding for text: '%s'", text[:50])
            return results

    async def embed_query(self, text: str) -> list[float]:
        token = _EMBED_PURPOSE.set("query")
        try:
            vectors = await self.embed([self._query_prefix + text])
        finally:
            _EMBED_PURPOSE.reset(token)
        return vectors[0] if vectors else []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        token = _EMBED_PURPOSE.set("documents")
        try:
            return await self.embed([self._document_prefix + text for text in texts])
        finally:
            _EMBED_PURPOSE.reset(token)
