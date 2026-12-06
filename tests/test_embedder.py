from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from assistant.memory.embedder import Embedder, OpenAICompatibleEmbedder
from assistant.memory.store import ChromaMemoryStore


class _RecordingTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})


@pytest.mark.asyncio
async def test_embed_reuses_one_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = _RecordingTransport()
    created: list[httpx.AsyncClient] = []
    original = httpx.AsyncClient

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        client = original(transport=transport, **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr("assistant.memory.embedder.httpx.AsyncClient", factory)
    embedder = OpenAICompatibleEmbedder(
        model="bge-m3",
        base_url="http://localhost:4000",
        api_key="sk-gateway",
    )

    await embedder.embed(["первый"])
    await embedder.embed(["второй"])

    assert len(created) == 1
    assert len(transport.requests) == 2
    assert all(
        request.headers["Authorization"] == "Bearer sk-gateway" for request in transport.requests
    )


class _CostTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={"x-litellm-response-cost": "0.00002"},
            json={
                "data": [{"index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            },
        )


@pytest.mark.asyncio
async def test_embed_reads_cost_from_gateway_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _CostTransport()
    original = httpx.AsyncClient

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        return original(transport=transport, **kwargs)

    monkeypatch.setattr("assistant.memory.embedder.httpx.AsyncClient", factory)
    embedder = OpenAICompatibleEmbedder(
        model="text-embedding-3-small",
        base_url="http://localhost:4000",
        api_key="sk-gateway",
    )

    await embedder.embed(["текст"])

    assert embedder.last_usage.input_tokens == 7
    assert embedder.last_usage.cost_usd == pytest.approx(0.00002)


@pytest.mark.asyncio
async def test_aclose_releases_client_and_allows_new_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _RecordingTransport()
    created: list[httpx.AsyncClient] = []
    original = httpx.AsyncClient

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        client = original(transport=transport, **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr("assistant.memory.embedder.httpx.AsyncClient", factory)
    embedder = OpenAICompatibleEmbedder(
        model="bge-m3",
        base_url="http://localhost:4000",
        api_key="sk-gateway",
    )

    await embedder.embed(["до закрытия"])
    first = created[0]
    await embedder.aclose()

    assert first.is_closed

    await embedder.embed(["после закрытия"])

    assert len(created) == 2
    await embedder.aclose()


class _ClosingEmbedder(Embedder):
    def __init__(self) -> None:
        self.closed = False

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_store_closes_embedder(tmp_path: Path) -> None:
    embedder = _ClosingEmbedder()
    store = ChromaMemoryStore(data_dir=tmp_path, embedder=embedder)

    await store.aclose()

    assert embedder.closed
