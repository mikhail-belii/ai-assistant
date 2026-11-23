from __future__ import annotations

import sqlite3
import tempfile
from collections.abc import Sequence
from pathlib import Path

import chromadb
import pytest

from assistant.core.contracts import Budget, MemoryItem, Task, ToolContext
from assistant.memory.embedder import Embedder
from assistant.memory.store import ChromaMemoryStore, SqliteMetadataStore
from assistant.testing.fakes import InMemoryMemoryStore
from assistant.tools_builtin.memory import ClearAllArgs, ClearAllTool, RememberTool


class HashEmbedder(Embedder):
    """Детерминированные embeddings для тестов (без обращения к API)."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_hash_vector(text) for text in texts]


def _hash_vector(text: str) -> list[float]:
    vec = [0.0] * 16
    for index, char in enumerate(text.lower()):
        vec[ord(char) % 16] += 1.0 + index * 0.001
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


class TestSqliteMetadataStore:
    @pytest.mark.asyncio
    async def test_save_and_get_by_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteMetadataStore(Path(tmp) / "metadata.db")
            item = MemoryItem(
                text="Тестовая запись",
                tags=["test"],
                category="notes",
                session_id="session_1",
            )
            await store.save(item)

            results = await store.get_by_ids([item.id])
            assert len(results) == 1
            assert results[0].text == "Тестовая запись"
            assert results[0].category == "notes"

    @pytest.mark.asyncio
    async def test_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteMetadataStore(Path(tmp) / "metadata.db")
            item = MemoryItem(text="Удаляемая запись")
            await store.save(item)

            await store.delete([item.id])
            results = await store.get_by_ids([item.id])
            assert results == []

    @pytest.mark.asyncio
    async def test_oldest_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteMetadataStore(Path(tmp) / "metadata.db")
            items: list[MemoryItem] = []
            for i in range(5):
                item = MemoryItem(text=f"Запись {i}")
                await store.save(item)
                items.append(item)

            oldest = await store.oldest_ids(2)
            assert len(oldest) == 2
            assert oldest[0] == items[0].id

    @pytest.mark.asyncio
    async def test_empty_operations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteMetadataStore(Path(tmp) / "metadata.db")

            results = await store.get_by_ids([])
            assert results == []

            await store.delete([])  # не должно упасть

    @pytest.mark.asyncio
    async def test_duplicate_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteMetadataStore(Path(tmp) / "metadata.db")
            item = MemoryItem(text="Первоначальный текст")
            await store.save(item)

            item.text = "Обновлённый текст"
            await store.save(item)

            results = await store.get_by_ids([item.id])
            assert len(results) == 1
            assert results[0].text == "Обновлённый текст"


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
    async def test_recall_restores_item_missing_in_sqlite(self, tmp_path: Path) -> None:
        """Старые записи могли попасть только в ChromaDB — они должны читаться."""
        client = chromadb.PersistentClient(path=str(tmp_path / "chroma_memory"))
        collection = client.create_collection("agent_memory", metadata={"hnsw:space": "cosine"})
        collection.upsert(
            ids=["Предпочтения: Python"],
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
        assert items[0].id == "Предпочтения: Python"
        assert items[0].category == "preference"
        assert items[0].tags == ["python"]

        with sqlite3.connect(tmp_path / "memory_metadata.db") as conn:
            rows = conn.execute("SELECT id FROM memory_items").fetchall()
        assert rows == [("Предпочтения: Python",)]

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
