from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import cast

logger = logging.getLogger(__name__)


class Embedder:
    """Абстракция над embedding API.

    ``embed_query`` и ``embed_documents`` разделяют префиксы/инструкции,
    которые требуют некоторые модели (например, ``nomic-embed-text`` или E5).
    Для моделей без инструкций префиксы пустые.
    """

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

    @property
    def signature(self) -> str:
        return (
            f"{self._model}|query_prefix={self._query_prefix!r}|"
            f"document_prefix={self._document_prefix!r}"
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import httpx

        if not texts:
            return []

        url = self._base_url + "/v1/embeddings"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "input": list(texts)},
            )
            resp.raise_for_status()
            raw_data: object = resp.json().get("data", [])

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
        vectors = await self.embed([self._query_prefix + text])
        return vectors[0] if vectors else []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.embed([self._document_prefix + text for text in texts])
