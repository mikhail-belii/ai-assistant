from __future__ import annotations

import logging
from collections.abc import Sequence

logger = logging.getLogger(__name__)


class Embedder:
    """Абстракция над embedding API."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError


class OpenAICompatibleEmbedder(Embedder):
    """Embeddings через OpenAI-compatible API (Ollama, OpenAI, и т.д.)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "ollama",
        timeout: float = 60.0,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import httpx

        url = self._base_url + "/v1/embeddings"
        results: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for text in texts:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={"model": self._model, "input": text},
                )
                resp.raise_for_status()
                data = resp.json()
                # OpenAI API returns {"data": [{"embedding": [...]}]}
                emb = data.get("data", [{}])[0].get("embedding", [])
                if not emb:
                    logger.warning("API returned empty embedding for text: '%s'", text[:50])
                results.append(emb if emb else [])
        return results
