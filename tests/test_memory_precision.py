from __future__ import annotations

import inspect
import logging
from collections.abc import Sequence
from pathlib import Path

import chromadb
import pytest

from assistant.config import Settings
from assistant.core.contracts import Budget, MemoryItem, Task, ToolContext
from assistant.memory.embedder import Embedder
from assistant.memory.store import ChromaMemoryStore, select_recall_items
from assistant.testing.fakes import InMemoryMemoryStore
from assistant.tools_builtin.memory import MAX_FACT_CHARS, RememberArgs, RememberTool


def _hash_vector(text: str, size: int = 16) -> list[float]:
    vec = [0.0] * size
    for index, char in enumerate(text.lower()):
        vec[ord(char) % size] += 1.0 + index * 0.001
    norm = sum(value * value for value in vec) ** 0.5 or 1.0
    return [value / norm for value in vec]


class HashEmbedder(Embedder):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_hash_vector(text) for text in texts]


class TestRememberToolPrecision:
    def _ctx(self) -> ToolContext:
        return ToolContext(
            task=Task(text="test", source="owner", budget=Budget(max_steps=10)),
            workdir=Path("."),
        )

    @pytest.mark.asyncio
    async def test_saves_explicit_instruction_separately(self) -> None:
        store = InMemoryMemoryStore()
        tool = RememberTool(store)

        result = await tool.run(
            RememberArgs(
                text="Владелец ездит на велосипеде.",
                instruction="При ответах про транспорт учитывай это.",
                category="preference",
            ),
            self._ctx(),
        )

        assert not result.is_error
        assert store.items[0].text == "Владелец ездит на велосипеде."
        assert store.items[0].instruction == "При ответах про транспорт учитывай это."

    @pytest.mark.asyncio
    async def test_normalizes_whitespace(self) -> None:
        store = InMemoryMemoryStore()
        tool = RememberTool(store)

        await tool.run(
            RememberArgs(text="  Владелец\n любит   кофе.  "),
            self._ctx(),
        )

        assert store.items[0].text == "Владелец любит кофе."

    @pytest.mark.asyncio
    async def test_rejects_too_long_fact(self) -> None:
        store = InMemoryMemoryStore()
        tool = RememberTool(store)

        result = await tool.run(
            RememberArgs(text="факт " * (MAX_FACT_CHARS // 4)),
            self._ctx(),
        )

        assert result.is_error
        assert "слишком длинный" in result.content.lower()
        assert store.items == []

    def test_description_asks_for_self_contained_fact(self) -> None:
        spec = RememberTool(InMemoryMemoryStore()).spec()

        assert "самодостаточно" in spec.description.lower()
        assert "содержательнее" in spec.description.lower()
        assert "instruction" in spec.description


class TestChromaMemoryStorePrecision:
    @pytest.mark.asyncio
    async def test_instruction_is_not_embedded_but_survives_roundtrip(
        self, tmp_path: Path
    ) -> None:
        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        await store.remember(
            MemoryItem(
                text="Владелец ездит на велосипеде.",
                instruction="При ответах про транспорт учитывай это.",
                category="preference",
            )
        )

        client = chromadb.PersistentClient(path=str(tmp_path / "chroma_memory"))
        data = client.get_collection("agent_memory").get(include=["documents", "metadatas"])

        assert data["documents"] == ["Владелец ездит на велосипеде."]
        assert data["metadatas"] is not None
        assert data["metadatas"][0]["instruction"] == "При ответах про транспорт учитывай это."

        items = await store.recall("Владелец ездит на велосипеде.")
        assert len(items) == 1
        assert items[0].text == "Владелец ездит на велосипеде."
        assert items[0].instruction == "При ответах про транспорт учитывай это."

    @pytest.mark.asyncio
    async def test_recall_logs_scores(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = ChromaMemoryStore(data_dir=tmp_path, embedder=HashEmbedder())
        await store.remember(MemoryItem(text="Владелец любит кофе."))

        with caplog.at_level(logging.INFO, logger="assistant.memory.store"):
            await store.recall("Владелец любит кофе.")

        messages = [
            record.getMessage()
            for record in caplog.records
            if record.name == "assistant.memory.store"
        ]
        score_messages = [
            message
            for message in messages
            if "ChromaDB recall: query=" in message and "scores=" in message
        ]
        assert score_messages
        assert "1.0" in score_messages[-1]


class TestSelectRecallItems:
    @staticmethod
    def _items(scores: Sequence[float]) -> list[MemoryItem]:
        return [
            MemoryItem(id=f"item-{index}", text=f"факт {index}", score=score)
            for index, score in enumerate(scores)
        ]

    def test_takes_everything_above_threshold(self) -> None:
        items = self._items([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])

        selected = select_recall_items(
            items, limit=10, threshold=0.4, near_max_score_window=10.0
        )

        assert [item.score for item in selected] == [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

    def test_adds_near_max_items_when_few_above_threshold(self) -> None:
        items = self._items([0.45, 0.42, 0.41, 0.39, 0.37, 0.20])

        selected = select_recall_items(
            items, limit=10, threshold=0.4, near_max_score_window=10.0
        )

        assert [item.score for item in selected] == [0.45, 0.42, 0.41, 0.39, 0.37]

    def test_no_relaxation_when_nothing_above_threshold(self) -> None:
        items = self._items([0.39, 0.37, 0.35])

        selected = select_recall_items(
            items, limit=10, threshold=0.4, near_max_score_window=10.0
        )

        assert selected == []

    def test_does_not_add_items_far_from_max(self) -> None:
        items = self._items([0.9, 0.85, 0.82, 0.35])

        selected = select_recall_items(
            items, limit=10, threshold=0.4, near_max_score_window=10.0
        )

        assert [item.score for item in selected] == [0.9, 0.85, 0.82]

    def test_respects_limit_and_deduplicates(self) -> None:
        items = self._items([0.9, 0.8, 0.7, 0.6, 0.5])
        items.append(MemoryItem(id=items[0].id, text="дубль", score=0.95))

        selected = select_recall_items(
            items, limit=3, threshold=0.4, near_max_score_window=10.0
        )

        assert [item.text for item in selected] == ["дубль", "факт 1", "факт 2"]


def test_default_recall_settings() -> None:
    recall_signature = inspect.signature(ChromaMemoryStore.recall)
    store_signature = inspect.signature(ChromaMemoryStore)
    fields = Settings.model_fields

    assert recall_signature.parameters["limit"].default == 10
    assert store_signature.parameters["recall_threshold"].default == 0.4
    assert store_signature.parameters["near_max_score_window"].default == 10.0
    assert fields["memory_recall_limit"].default == 10
    assert fields["memory_recall_threshold"].default == 0.4
    assert fields["memory_near_max_score_window"].default == 10.0
