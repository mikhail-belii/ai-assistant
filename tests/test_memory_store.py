from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import chromadb
import pytest

from assistant.core.contracts import Budget, MemoryItem, Task, ToolContext
from assistant.memory.embedder import Embedder, OpenAICompatibleEmbedder
from assistant.memory.store import ChromaMemoryStore
from assistant.testing.fakes import InMemoryMemoryStore
from assistant.tools_builtin.memory import ClearAllArgs, ClearAllTool, RememberTool


class HashEmbedder(Embedder):
    """Детерминированные embeddings для тестов (без обращения к API)."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_hash_vector(text) for text in texts]


class AltHashEmbedder(Embedder):
    """Другая модель с другой размерностью — для проверки переиндексации."""

    @property
    def signature(self) -> str:
        return "alt-hash-32"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_hash_vector(text, size=32) for text in texts]


def _hash_vector(text: str, size: int = 16) -> list[float]:
    vec = [0.0] * size
    for index, char in enumerate(text.lower()):
        vec[ord(char) % size] += 1.0 + index * 0.001
    norm = sum(value * value for value in vec) ** 0.5 or 1.0
    return [value / norm for value in vec]


class TestInMemoryMemoryStore:
    @pytest.mark.asyncio
    async def test_remember_and_recall(self) -> None:
        store = InMemoryMemoryStore()
        item = MemoryItem(text="Предпочитаю использовать pytest для тестов")
        await store.remember(item)
        item1 = MemoryItem(text="Вайбанем pytest'ом?")
        await store.remember(item1)

        results = await store.recall("pytest тесты")
        assert len(results) == 1
        assert results[0].text == item.text

    @pytest.mark.asyncio
    async def test_recall_no_match(self) -> None:
        store = InMemoryMemoryStore()
        await store.remember(MemoryItem(text="Код на Python"))

        results = await store.recall("javascript react")
        assert results == []

    @pytest.mark.asyncio
    async def test_recall_with_tags(self) -> None:
        store = InMemoryMemoryStore()
        item = MemoryItem(
            text="Используем black для форматирования",
            tags=["python", "formatting"],
        )
        await store.remember(item)

        results = await store.recall("formatting black")
        assert len(results) == 1
        assert results[0].tags == ["python", "formatting"]

    @pytest.mark.asyncio
    async def test_recall_limit(self) -> None:
        store = InMemoryMemoryStore()
        for i in range(10):
            await store.remember(MemoryItem(text=f"Задача {i}"))

        results = await store.recall("задача")
        assert len(results) <= 5

    @pytest.mark.asyncio
    async def test_recall_with_initial_items(self) -> None:
        items = [
            MemoryItem(text="Используем uv для зависимостей"),
            MemoryItem(text="Проект на FastAPI"),
        ]
        store = InMemoryMemoryStore(items)

        results = await store.recall("зависимостей uv")
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_score_is_set(self) -> None:
        store = InMemoryMemoryStore()
        await store.remember(MemoryItem(text="Предпочитаю асинхронный код"))

        results = await store.recall("асинхронный код")
        assert len(results) == 1
        assert results[0].score > 0


class TestClearAllTool:
    @pytest.mark.asyncio
    async def test_clear_all_requires_confirmation(self) -> None:
        store = InMemoryMemoryStore()
        await store.remember(MemoryItem(text="Тестовая запись"))

        tool = ClearAllTool(store)
        ctx = ToolContext(
            task=Task(text="test", source="owner", budget=Budget(max_steps=10)),
            workdir=Path("."),
        )
        result = await tool.run(ClearAllArgs(confirm="нет"), ctx)
        assert result.is_error
        assert "очистить всё" in result.content.lower()

        # Записи должны остаться
        assert len(store.items) == 1

    @pytest.mark.asyncio
    async def test_clear_all_clears_all_items(self) -> None:
        store = InMemoryMemoryStore()
        for i in range(3):
            await store.remember(MemoryItem(text=f"Запись {i}"))

        tool = ClearAllTool(store)
        ctx = ToolContext(
            task=Task(text="test", source="owner", budget=Budget(max_steps=10)),
            workdir=Path("."),
        )
        result = await tool.run(ClearAllArgs(confirm="очистить всё"), ctx)

        assert not result.is_error
        assert "удалено 3" in result.content.lower()
        assert len(store.items) == 0

    @pytest.mark.asyncio
    async def test_clear_all_empty_memory(self) -> None:
        store = InMemoryMemoryStore()

        tool = ClearAllTool(store)
        ctx = ToolContext(
            task=Task(text="test", source="owner", budget=Budget(max_steps=10)),
            workdir=Path("."),
        )
        result = await tool.run(ClearAllArgs(confirm="очистить всё"), ctx)

        assert not result.is_error
        assert "удалено 0" in result.content.lower()


def test_remember_tool_description_encourages_proactive_saving() -> None:
    tool = RememberTool(InMemoryMemoryStore())
    spec = tool.spec()

    assert "проактивно" in spec.description.lower()
    assert "без просьбы" in spec.description.lower()
    assert "preference" in spec.description
    assert "секреты" in spec.description


class TestChromaMemoryStore:
    @pytest.mark.asyncio
    async def test_recall_survives_restart(self, tmp_path: Path) -> None:
        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        await store.remember(MemoryItem(text="Пользователь любит кофе без сахара."))

        restarted = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        items = await restarted.recall("Пользователь любит кофе без сахара.")

        assert [item.text for item in items] == ["Пользователь любит кофе без сахара."]

    @pytest.mark.asyncio
    async def test_recall_reads_text_and_metadata_from_chroma(self, tmp_path: Path) -> None:
        """Текст и метаданные берутся напрямую из ChromaDB, без SQLite."""
        client = chromadb.PersistentClient(path=str(tmp_path / "chroma_memory"))
        collection = client.create_collection("agent_memory", metadata={"hnsw:space": "cosine"})
        collection.upsert(
            ids=["memory-1"],
            embeddings=[_hash_vector("Предпочтения: Python, React")],
            documents=["Предпочтения: Python, React"],
            metadatas=[
                {
                    "category": "preference",
                    "tags": '["python"]',
                    "created_at": "2026-01-01T00:00:00+00:00",
                }
            ],
        )

        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        items = await store.recall("Предпочтения: Python, React")

        assert len(items) == 1
        assert items[0].id == "memory-1"
        assert items[0].text == "Предпочтения: Python, React"
        assert items[0].category == "preference"
        assert items[0].tags == ["python"]
        assert items[0].created_at.isoformat() == "2026-01-01T00:00:00+00:00"
        assert not (tmp_path / "memory_metadata.db").exists()

    @pytest.mark.asyncio
    async def test_recall_without_metadata_does_not_fail(self, tmp_path: Path) -> None:
        client = chromadb.PersistentClient(path=str(tmp_path / "chroma_memory"))
        collection = client.create_collection("agent_memory", metadata={"hnsw:space": "cosine"})
        collection.upsert(
            ids=["legacy-id"],
            embeddings=[_hash_vector("Кирилл, мужчина, 20 лет")],
            documents=["Кирилл, мужчина, 20 лет"],
        )

        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        items = await store.recall("Кирилл, мужчина, 20 лет")

        assert len(items) == 1
        assert items[0].text == "Кирилл, мужчина, 20 лет"
        assert items[0].category == "general"

    @pytest.mark.asyncio
    async def test_clear_all_clears_chroma_only_items(self, tmp_path: Path) -> None:
        client = chromadb.PersistentClient(path=str(tmp_path / "chroma_memory"))
        collection = client.create_collection("agent_memory", metadata={"hnsw:space": "cosine"})
        collection.upsert(
            ids=["legacy-id"],
            embeddings=[_hash_vector("Запись только в ChromaDB")],
            documents=["Запись только в ChromaDB"],
        )

        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        deleted = await store.clear_all()

        assert deleted == 1
        assert await store.recall("Запись только в ChromaDB") == []

    @pytest.mark.asyncio
    async def test_remember_skips_exact_duplicates(self, tmp_path: Path) -> None:
        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        await store.remember(MemoryItem(text="Одна и та же запись"))
        await store.remember(MemoryItem(text="Одна и та же запись"))

        assert await store.clear_all() == 1

    @pytest.mark.asyncio
    async def test_score_is_cosine_similarity(self, tmp_path: Path) -> None:
        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        await store.remember(MemoryItem(text="Пользователь любит кофе без сахара."))

        items = await store.recall("Пользователь любит кофе без сахара.")

        assert len(items) == 1
        assert items[0].score == pytest.approx(1.0, abs=1e-4)

    @pytest.mark.asyncio
    async def test_reindex_on_embedder_change(self, tmp_path: Path) -> None:
        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        await store.remember(MemoryItem(text="Первая запись"))
        await store.remember(MemoryItem(text="Вторая запись"))

        restarted = ChromaMemoryStore(data_dir=tmp_path, embedder=AltHashEmbedder())
        items = await restarted.recall("Первая запись", limit=10)

        assert {item.text for item in items} == {"Первая запись", "Вторая запись"}

        client = chromadb.PersistentClient(path=str(tmp_path / "chroma_memory"))
        assert [collection.name for collection in client.list_collections()] == ["agent_memory"]
        collection = client.get_collection("agent_memory")
        assert collection.metadata is not None
        assert collection.metadata["embedding_signature"] == "alt-hash-32"
        assert collection.count() == 2

        embeddings = collection.get(include=["embeddings"])["embeddings"]
        assert embeddings is not None
        assert all(len(vector) == 32 for vector in embeddings)


class TestEmbedderPrefixes:
    @pytest.mark.asyncio
    async def test_query_and_document_prefixes(self) -> None:
        class RecordingEmbedder(OpenAICompatibleEmbedder):
            def __init__(self) -> None:
                super().__init__(
                    model="test-model",
                    base_url="http://localhost:1",
                    query_prefix="query: ",
                    document_prefix="passage: ",
                )
                self.inputs: list[str] = []

            async def embed(self, texts: Sequence[str]) -> list[list[float]]:
                self.inputs.extend(texts)
                return [[1.0] for _ in texts]

        embedder = RecordingEmbedder()

        assert await embedder.embed_query("спортпит") == [1.0]
        assert await embedder.embed_documents(["факт 1", "факт 2"]) == [[1.0], [1.0]]
        assert embedder.inputs == [
            "query: спортпит",
            "passage: факт 1",
            "passage: факт 2",
        ]
        assert "test-model" in embedder.signature
        assert "query: " in embedder.signature


class _FailingEmbedder(Embedder):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError("embedding service down")


@pytest.mark.asyncio
async def test_recall_falls_back_without_traceback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = ChromaMemoryStore(data_dir=tmp_path, embedder=_FailingEmbedder())

    with caplog.at_level(logging.WARNING, logger="assistant.memory.store"):
        items = await store.recall("что-нибудь")

    assert items == []
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings
    # Для ожидаемого сбоя embeddings не печатаем traceback — только короткое предупреждение.
    assert all(record.exc_info is None for record in warnings)
