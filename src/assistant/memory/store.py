from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import chromadb
from opentelemetry import trace

from assistant.core.contracts import MemoryItem
from assistant.memory.embedder import Embedder

logger = logging.getLogger(__name__)

# Если сервис embeddings недоступен, не долбим его на каждое сообщение:
# пропускаем попытки на это время и предупреждаем в лог один раз.
_EMBEDDING_COOLDOWN_S = 60.0


def select_recall_items(
    items: Sequence[MemoryItem],
    *,
    limit: int,
    threshold: float,
) -> list[MemoryItem]:
    """Отбирает для контекста записи со score не ниже ``threshold``."""
    sorted_items = sorted(items, key=lambda item: -item.score)
    deduped: list[MemoryItem] = []
    seen: set[str] = set()
    for item in sorted_items:
        if item.id in seen:
            continue
        seen.add(item.id)
        deduped.append(item)

    return [item for item in deduped if item.score >= threshold][:limit]


class ChromaMemoryStore:
    """Векторная память.

    ChromaDB — единственный источник истины: в ней лежат векторы, тексты
    и метаданные. При поиске записи собираются напрямую из ответа ChromaDB,
    без дополнительных запросов в SQLite, поэтому память переживает
    перезапуск агента.

    В метаданных коллекции хранится сигнатура embedding-модели. Если модель
    или её префиксы изменились, при первом обращении память автоматически
    переиндексируется в новую коллекцию.
    """

    def __init__(
        self,
        data_dir: Path,
        embedder: Embedder,
        max_items: int = 1000,
        collection_name: str = "agent_memory",
        recall_threshold: float = 0.4,
    ) -> None:
        self._embedder = embedder
        self._max_items = max_items
        self._recall_threshold = recall_threshold
        self._collection_name = collection_name
        self._embedding_signature = embedder.signature
        self._embedding_retry_at = 0.0
        self._embedding_down_warned = False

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
            self._collection = self._create_collection(collection_name)

        stored_signature = (self._collection.metadata or {}).get("embedding_signature")
        self._needs_reindex = stored_signature != self._embedding_signature
        self._reindex_lock = asyncio.Lock()
        if self._needs_reindex:
            logger.warning(
                "ChromaMemoryStore: коллекция '%s' построена сигнатурой %r, текущая %r — "
                "при первом обращении будет переиндексация",
                collection_name,
                stored_signature,
                self._embedding_signature,
            )

    def _create_collection(self, name: str) -> chromadb.Collection:
        return self._chroma_client.create_collection(
            name=name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_signature": self._embedding_signature,
            },
        )

    async def aclose(self) -> None:
        """Закрывает сетевые ресурсы embedding-адаптера."""
        await self._embedder.aclose()

    async def _ensure_index(self) -> None:
        """Переиндексирует память, если сменилась embedding-модель."""
        if not self._needs_reindex:
            return
        async with self._reindex_lock:
            if not self._needs_reindex:
                return
            with trace.get_tracer(__name__).start_as_current_span("assistant.memory.reindex"):
                await self._reindex()
            self._needs_reindex = False

    async def _reindex(self) -> None:
        """Перестраивает коллекцию векторами текущей модели.

        Старая коллекция удаляется только после успешного построения новой,
        поэтому при ошибке embedding данные не теряются.
        """
        data = self._collection.get(include=["documents", "metadatas"])
        ids = list(data.get("ids") or [])
        documents = cast(Sequence[str | None] | None, data.get("documents"))
        metadatas = cast(Sequence[dict[str, object] | None] | None, data.get("metadatas"))

        logger.warning(
            "ChromaMemoryStore: переиндексация %d записей под %s",
            len(ids),
            self._embedding_signature,
        )

        if not ids:
            self._chroma_client.delete_collection(self._collection_name)
            self._collection = self._create_collection(self._collection_name)
            return

        temp_name = f"{self._collection_name}_reindex_{uuid4().hex[:8]}"
        temp_collection = self._create_collection(temp_name)
        try:
            batch_size = 64
            for start in range(0, len(ids), batch_size):
                batch_ids = ids[start : start + batch_size]
                batch_documents = [
                    (documents[index] if documents and index < len(documents) else "") or ""
                    for index in range(start, start + len(batch_ids))
                ]
                batch_metadatas = [
                    metadatas[index] if metadatas and index < len(metadatas) else None
                    for index in range(start, start + len(batch_ids))
                ]
                vectors = await self._embedder.embed_documents(batch_documents)
                if len(vectors) != len(batch_documents) or any(not vector for vector in vectors):
                    raise RuntimeError(
                        "embedding API вернул неполные векторы при переиндексации памяти"
                    )
                temp_collection.upsert(
                    ids=batch_ids,
                    embeddings=cast(Any, vectors),
                    documents=batch_documents,
                    metadatas=cast(Any, batch_metadatas),
                )

            self._chroma_client.delete_collection(self._collection_name)
            temp_collection.modify(name=self._collection_name)
            self._collection = self._chroma_client.get_collection(self._collection_name)
            logger.warning("ChromaMemoryStore: переиндексация завершена")
        except Exception:
            try:
                self._chroma_client.delete_collection(temp_name)
            except Exception:
                logger.exception("Не удалось удалить временную коллекцию '%s'", temp_name)
            raise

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
            else:
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=UTC)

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
        raw_instruction = metadata.get("instruction")

        return MemoryItem(
            id=item_id,
            text=document or "",
            instruction=str(raw_instruction) if raw_instruction else None,
            tags=tags,
            created_at=created_at,
            session_id=str(raw_session) if raw_session else None,
            task_text=str(raw_task) if raw_task else None,
            category=str(raw_category) if raw_category else "general",
        )

    def _items_from_chroma(
        self,
        ids: Sequence[str],
        documents: Sequence[str | None] | None,
        metadatas: Sequence[dict[str, object] | None] | None,
    ) -> list[MemoryItem]:
        """Собирает MemoryItem напрямую из ответа ChromaDB."""
        items: list[MemoryItem] = []
        for index, item_id in enumerate(ids):
            document = documents[index] if documents and index < len(documents) else ""
            metadata = metadatas[index] if metadatas and index < len(metadatas) else None
            items.append(self._item_from_chroma(item_id, document or "", metadata))
        return items

    async def _all_items(self) -> list[MemoryItem]:
        """Все записи из ChromaDB в одном запросе."""
        data = self._collection.get(include=["documents", "metadatas"])
        return self._items_from_chroma(
            data.get("ids") or [],
            cast(Sequence[str | None] | None, data.get("documents")),
            cast(Sequence[dict[str, object] | None] | None, data.get("metadatas")),
        )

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
        candidates = [item.model_copy(update={"score": score}) for score, _, item in scored]
        return select_recall_items(
            candidates,
            limit=limit,
            threshold=self._recall_threshold,
        )

    async def recall(self, query: str, limit: int = 10) -> list[MemoryItem]:
        tracer = trace.get_tracer(__name__)
        with tracer.start_as_current_span(
            "assistant.memory.recall",
            attributes={
                "assistant.memory.limit": limit,
                "assistant.memory.recall_threshold": self._recall_threshold,
            },
        ) as span:
            items = await self._recall_impl(query, limit)
            span.set_attribute("assistant.memory.items", len(items))
            if items:
                span.set_attribute("assistant.memory.top_score", items[0].score)
            return items

    def _embedding_available(self) -> bool:
        return time.monotonic() >= self._embedding_retry_at

    def _mark_embedding_down(self, exc: Exception) -> None:
        self._embedding_retry_at = time.monotonic() + _EMBEDDING_COOLDOWN_S
        if self._embedding_down_warned:
            return
        self._embedding_down_warned = True
        logger.warning(
            "Память: embeddings недоступны (%s); использую поиск по словам. "
            "Проверьте сервис из embeddings.toml.",
            type(exc).__name__,
        )

    async def _recall_impl(self, query: str, limit: int = 10) -> list[MemoryItem]:
        if not self._embedding_available():
            return await self._word_recall(query, limit)
        try:
            await self._ensure_index()
        except Exception as exc:
            self._mark_embedding_down(exc)
            return await self._word_recall(query, limit)
        try:
            vec = await self._embedder.embed_query(query)
        except Exception as exc:
            self._mark_embedding_down(exc)
            return await self._word_recall(query, limit)
        self._embedding_down_warned = False
        self._embedding_retry_at = 0.0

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
        except Exception as exc:
            logger.warning(
                "Память: ошибка запроса ChromaDB (%s); использую поиск по словам",
                type(exc).__name__,
            )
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
        documents_list = raw_documents[0] if raw_documents else None
        metadatas_list = (
            cast(list[dict[str, object] | None], raw_metadatas[0]) if raw_metadatas else None
        )

        logger.info(
            "ChromaDB recall: query='%s', found=%d, ids=%s, documents=%s",
            query[:80],
            len(ids_list),
            ids_list[:5],
            (documents_list or [])[:5],
        )

        items = self._items_from_chroma(ids_list, documents_list, metadatas_list)

        # ChromaDB cosine distance: 0 = одинаковые, 1 = ортогональные, 2 = противоположные.
        # score — это cosine similarity, а не произвольная шкала.
        dist_map: dict[str, float] = {}
        for item_id, dist in zip(ids_list, distances_list, strict=True):
            dist_map[item_id] = float(dist)

        matched: list[MemoryItem] = []
        for item in items:
            dist = dist_map.get(item.id)
            score = max(0.0, 1.0 - dist) if dist is not None else 0.0
            matched.append(item.model_copy(update={"score": score}))

        matched.sort(key=lambda item: -item.score)

        selected = select_recall_items(
            matched,
            limit=limit,
            threshold=self._recall_threshold,
        )

        scores = [round(item.score, 4) for item in matched]
        logger.info(
            "ChromaDB recall: query='%s', scores=%s, kept=%d (threshold=%.2f)",
            query[:80],
            scores,
            len(selected),
            self._recall_threshold,
        )
        return selected

    async def remember(self, item: MemoryItem) -> None:
        await self._ensure_index()

        # В embedding и документ попадает только сам факт. Инструкция по его
        # применению — отдельное поле метаданных, а не часть вектора.
        text = " ".join(item.text.split())
        if not text:
            raise ValueError("Нельзя сохранить пустой факт в память")
        instruction = " ".join((item.instruction or "").split()) or None

        normalized = self._normalize_text(text)
        existing = await self._all_items()
        if any(self._normalize_text(old.text) == normalized for old in existing):
            logger.debug("Duplicate memory item skipped: %s", item.id)
            return

        try:
            vectors = await self._embedder.embed_documents([text])
        except Exception as exc:
            logger.warning(
                "Память: не удалось получить embedding для записи (%s)",
                type(exc).__name__,
            )
            raise RuntimeError(
                "Не удалось построить embedding для записи памяти; запись не сохранена"
            ) from exc

        vec = vectors[0] if vectors else []
        if not vec:
            raise RuntimeError(
                "Модель embeddings вернула пустой вектор; запись памяти не сохранена"
            )

        # Save text, metadata and embedding together in ChromaDB
        try:
            logger.info("ChromaDB upsert: id=%s, vec_len=%d", item.id, len(vec))
            self._collection.upsert(
                ids=[item.id],
                embeddings=[vec],
                documents=[text],
                metadatas=[
                    {
                        "category": item.category,
                        "instruction": instruction or "",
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
                "Memory saved: id=%s, category=%s, text=%s", item.id, item.category, text[:100]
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
        """Удаляет все записи из ChromaDB."""
        ids = self._collection.get(include=[])["ids"] or []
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
