from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import chromadb

from assistant.core.contracts import MemoryItem
from assistant.memory.embedder import Embedder

logger = logging.getLogger(__name__)

_METADATA_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_items (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    session_id TEXT,
    task_text TEXT,
    category TEXT NOT NULL DEFAULT 'general'
);
CREATE INDEX IF NOT EXISTS idx_memory_category ON memory_items(category);
CREATE INDEX IF NOT EXISTS idx_memory_tags ON memory_items(tags);
CREATE INDEX IF NOT EXISTS idx_memory_created ON memory_items(created_at);
"""


class SqliteMetadataStore:
    """Хранит метаданные MemoryItem в SQLite."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(_METADATA_SCHEMA)

    async def save(self, item: MemoryItem) -> None:
        await asyncio.to_thread(self._save, item)

    async def get_by_ids(self, ids: Sequence[str]) -> list[MemoryItem]:
        return await asyncio.to_thread(self._get_by_ids, ids)

    async def delete(self, ids: Sequence[str]) -> None:
        await asyncio.to_thread(self._delete, ids)

    async def oldest_ids(self, count: int) -> list[str]:
        return await asyncio.to_thread(self._oldest_ids, count)

    async def all_ids(self) -> list[str]:
        """Получить все ID записей."""
        return await asyncio.to_thread(self._all_ids)

    def _all_ids(self) -> list[str]:
        with self._connection() as conn:
            rows = conn.execute("SELECT id FROM memory_items").fetchall()
        return [row["id"] for row in rows]

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _save(self, item: MemoryItem) -> None:
        with self._connection() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO memory_items
                   (id, text, tags, created_at, session_id, task_text, category)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    item.id,
                    item.text,
                    json.dumps(item.tags, ensure_ascii=False),
                    item.created_at.isoformat(),
                    item.session_id,
                    item.task_text,
                    item.category,
                ),
            )

    def _get_by_ids(self, ids: Sequence[str]) -> list[MemoryItem]:
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM memory_items WHERE id IN ({placeholders})", ids
            ).fetchall()
        return [_row_to_item(row) for row in rows]

    def _delete(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._connection() as conn:
            conn.execute(f"DELETE FROM memory_items WHERE id IN ({placeholders})", ids)

    def _oldest_ids(self, count: int) -> list[str]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT id FROM memory_items ORDER BY created_at ASC LIMIT ?", (count,)
            ).fetchall()
        return [row["id"] for row in rows]


def _row_to_item(row: sqlite3.Row) -> MemoryItem:
    return MemoryItem(
        id=row["id"],
        text=row["text"],
        tags=json.loads(row["tags"]),
        created_at=row["created_at"],
        session_id=row["session_id"],
        task_text=row["task_text"],
        category=row["category"],
    )


# ---------------------------------------------------------------------------
# ChromaMemoryStore
# ---------------------------------------------------------------------------


class ChromaMemoryStore:
    """Векторная память.

    ChromaDB — источник истины: в ней лежат векторы, тексты и метаданные.
    SQLite — вторичный кэш метаданных (исторически). Если SQLite пуст,
    потерян или рассинхронизирован с ChromaDB, записи восстанавливаются
    из ChromaDB, поэтому память переживает перезапуск агента.
    """

    def __init__(
        self,
        data_dir: Path,
        embedder: Embedder,
        max_items: int = 1000,
        collection_name: str = "agent_memory",
        recall_threshold: float = 0.65,
    ) -> None:
        self._embedder = embedder
        self._max_items = max_items
        self._recall_threshold = recall_threshold
        self._metadata_store = SqliteMetadataStore(data_dir / "memory_metadata.db")

        data_dir.mkdir(parents=True, exist_ok=True)
        chroma_path = str(data_dir / "chroma_memory")
        logger.info("ChromaMemoryStore: data_dir=%s, chroma_path=%s", data_dir, chroma_path)
        self._chroma_client = chromadb.PersistentClient(path=chroma_path)

        # Всегда используем существующую коллекцию, если она есть
        try:
            self._collection = self._chroma_client.get_collection(name=collection_name)
            count = self._collection.count()
            logger.info(
                "ChromaMemoryStore: коллекция '%s' существует, записей=%d", collection_name, count
            )
        except Exception:
            logger.info("Создаю новую коллекцию '%s'", collection_name)
            self._collection = self._chroma_client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join(text.lower().split())

    def _item_from_chroma(
        self,
        item_id: str,
        document: str,
        metadata: dict[str, object] | None,
    ) -> MemoryItem:
        """Собирает MemoryItem из документа и метаданных ChromaDB."""
        metadata = metadata or {}

        created_at = datetime.now(UTC)
        raw_created = metadata.get("created_at")
        if isinstance(raw_created, str) and raw_created:
            try:
                created_at = datetime.fromisoformat(raw_created)
            except ValueError:
                logger.warning("Некорректный created_at в ChromaDB: %r", raw_created)

        tags: list[str] = []
        raw_tags = metadata.get("tags")
        parsed_tags: object = None
        if isinstance(raw_tags, str) and raw_tags:
            try:
                parsed_tags = json.loads(raw_tags)
            except json.JSONDecodeError:
                parsed_tags = [tag.strip() for tag in raw_tags.split(",")]
        elif isinstance(raw_tags, list):
            parsed_tags = cast(list[object], raw_tags)
        if isinstance(parsed_tags, list):
            tags = [str(tag) for tag in cast(list[object], parsed_tags)]

        raw_category = metadata.get("category")
        raw_session = metadata.get("session_id")
        raw_task = metadata.get("task_text")

        return MemoryItem(
            id=item_id,
            text=document or "",
            tags=tags,
            created_at=created_at,
            session_id=str(raw_session) if raw_session else None,
            task_text=str(raw_task) if raw_task else None,
            category=str(raw_category) if raw_category else "general",
        )

    async def _all_items(self) -> list[MemoryItem]:
        """Все записи из ChromaDB; недостающие метаданные чинятся в SQLite."""
        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        if not ids:
            return []

        documents = data.get("documents") or []
        metadatas = cast(list[dict[str, object] | None], data.get("metadatas") or [])

        stored = await self._metadata_store.get_by_ids(ids)
        by_id = {item.id: item for item in stored}

        items: list[MemoryItem] = []
        missing: list[MemoryItem] = []
        for index, item_id in enumerate(ids):
            document = documents[index] if index < len(documents) else ""
            metadata = metadatas[index] if index < len(metadatas) else None
            item = by_id.get(item_id)
            if item is None:
                item = self._item_from_chroma(item_id, document, metadata)
                missing.append(item)
            items.append(item)

        for item in missing:
            logger.warning(
                "ChromaDB содержит запись '%s', которой нет в SQLite — восстанавливаю метаданные",
                item.id,
            )
            await self._metadata_store.save(item)

        return items

    async def _word_recall(self, query: str, limit: int) -> list[MemoryItem]:
        """Fallback без embeddings: поиск по словам в ChromaDB."""
        all_items = await self._all_items()
        if not all_items:
            return []

        words = {w.lower().strip(".,!?:;") for w in query.split() if len(w) > 2}
        if not words:
            return all_items[:limit]

        scored: list[tuple[float, int, MemoryItem]] = []
        for index, item in enumerate(all_items):
            item_words = {w.lower().strip(".,!?:;") for w in item.text.split()}
            score = float(len(words & item_words))
            score += len(words & {t.lower() for t in item.tags}) * 2
            if item.category != "general":
                score += 0.5
            if score > 0:
                scored.append((score, index, item))

        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        result: list[MemoryItem] = []
        for score, _, item in scored:
            if score < self._recall_threshold:
                break
            item_with_score = item.model_copy()
            item_with_score.score = score
            result.append(item_with_score)
            if len(result) >= limit:
                break
        return result

    async def recall(self, query: str, limit: int = 5) -> list[MemoryItem]:
        try:
            embedding = await self._embedder.embed([query])
        except Exception:
            logger.exception("Не удалось получить embedding для query, использую word-recall")
            return await self._word_recall(query, limit)

        vec = embedding[0] if embedding else []
        if not vec:
            logger.warning("Embedding пустой для query: '%s', использую word-recall", query[:50])
            return await self._word_recall(query, limit)

        total = self._collection.count()
        logger.info("ChromaDB recall: query='%s', total_items=%d", query[:80], total)
        if total == 0:
            return []

        try:
            results = self._collection.query(
                query_embeddings=[vec],
                n_results=min(limit * 2, self._max_items),
                include=["documents", "distances", "metadatas"],
            )
        except Exception:
            logger.exception("ChromaDB query failed, использую word-recall")
            return await self._word_recall(query, limit)

        raw_ids = results.get("ids")
        raw_distances = results.get("distances")
        raw_documents = results.get("documents")
        raw_metadatas = results.get("metadatas")

        if not raw_ids or not raw_distances:
            logger.warning("ChromaDB вернул пустые результаты для query: '%s'", query[:50])
            return []

        ids_list = raw_ids[0]
        distances_list = raw_distances[0]
        documents_list = raw_documents[0] if raw_documents else []
        metadatas_list = (
            cast(list[dict[str, object] | None], raw_metadatas[0]) if raw_metadatas else []
        )

        logger.info(
            "ChromaDB recall: query='%s', found=%d, ids=%s, documents=%s",
            query[:80],
            len(ids_list),
            ids_list[:5],
            documents_list[:5],
        )

        # cosine distance: 0 = одинаковые, 2 = противоположные
        dist_map: dict[str, float] = {}
        for item_id, dist in zip(ids_list, distances_list, strict=True):
            dist_map[item_id] = float(dist)

        stored = await self._metadata_store.get_by_ids(ids_list)
        by_id = {item.id: item for item in stored}

        matched: list[MemoryItem] = []
        for index, chroma_id in enumerate(ids_list):
            item = by_id.get(chroma_id)
            if item is None:
                document = documents_list[index] if index < len(documents_list) else ""
                metadata = metadatas_list[index] if index < len(metadatas_list) else None
                item = self._item_from_chroma(chroma_id, document, metadata)
                logger.info(
                    "Запись '%s' найдена в ChromaDB, но отсутствует в SQLite — восстанавливаю",
                    chroma_id,
                )
                await self._metadata_store.save(item)

            dist = dist_map.get(chroma_id)
            score = max(0.0, 1.0 - dist / 2.0) if dist is not None else 0.5
            matched.append(item.model_copy(update={"score": score}))

        matched.sort(key=lambda item: -item.score)

        unique: list[MemoryItem] = []
        seen: set[str] = set()
        for item in matched:
            if item.id in seen:
                continue
            if item.score < self._recall_threshold:
                break
            seen.add(item.id)
            unique.append(item)

        logger.info(
            "ChromaDB recall result: %d items (threshold=%.2f) for query '%s'",
            len(unique), self._recall_threshold, query[:80],
        )
        return unique[:limit]

    async def remember(self, item: MemoryItem) -> None:
        normalized = self._normalize_text(item.text)
        existing = await self._all_items()
        if any(self._normalize_text(old.text) == normalized for old in existing):
            logger.debug("Duplicate memory item skipped: %s", item.id)
            return

        try:
            embedding = await self._embedder.embed([item.text])
        except Exception as exc:
            logger.exception("Не удалось получить embedding для memory item")
            raise RuntimeError(
                "Не удалось построить embedding для записи памяти; запись не сохранена"
            ) from exc

        vec = embedding[0] if embedding else []
        if not vec:
            raise RuntimeError(
                "Модель embeddings вернула пустой вектор; запись памяти не сохранена"
            )

        # Save metadata
        await self._metadata_store.save(item)

        # Save embedding
        try:
            logger.info("ChromaDB upsert: id=%s, vec_len=%d", item.id, len(vec))
            self._collection.upsert(
                ids=[item.id],
                embeddings=[vec],
                documents=[item.text],
                metadatas=[
                    {
                        "category": item.category,
                        "tags": json.dumps(item.tags, ensure_ascii=False),
                        "session_id": item.session_id or "",
                        "task_text": item.task_text or "",
                        "created_at": item.created_at.isoformat(),
                    }
                ],
            )
            check = self._collection.get(ids=[item.id], include=[])
            if not check or not check["ids"]:
                raise RuntimeError(f"ChromaDB не сохранил запись id={item.id}")
            logger.info(
                "Memory saved: id=%s, category=%s, text=%s", item.id, item.category, item.text[:100]
            )
        except Exception as exc:
            logger.exception("ChromaDB upsert failed for id=%s, vec_len=%d", item.id, len(vec))
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"Не удалось сохранить запись памяти: {exc}") from exc

        # Enforce max items
        await self._enforce_limit()

    async def forget(self, ids: Sequence[str]) -> int:
        """Удалить записи по ID. Возвращает количество удалённых."""
        if not ids:
            return 0
        await self._metadata_store.delete(ids)
        try:
            self._collection.delete(ids=list(ids))
        except Exception:
            logger.exception("ChromaDB delete failed")
        return len(ids)

    async def forget_by_query(self, query: str, limit: int = 10) -> int:
        """Находит и удаляет записи по текстовому совпадению."""
        items = await self.recall(query, limit=limit)
        if not items:
            return 0
        ids = [item.id for item in items]
        return await self.forget(ids)

    async def clear_all(self) -> int:
        """Удаляет все записи из ChromaDB и SQLite."""
        chroma_ids = self._collection.get(include=[])["ids"] or []
        sqlite_ids = await self._metadata_store.all_ids()
        ids = sorted(set(chroma_ids) | set(sqlite_ids))
        if not ids:
            return 0
        await self.forget(ids)
        return len(ids)

    async def _enforce_limit(self) -> None:
        current_count = self._collection.count()
        if current_count <= self._max_items:
            return

        items = await self._all_items()
        items.sort(key=lambda item: item.created_at)
        excess = current_count - self._max_items
        oldest = [item.id for item in items[:excess]]
        if oldest:
            await self.forget(oldest)
