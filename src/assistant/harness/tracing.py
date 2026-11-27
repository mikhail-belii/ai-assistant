from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from assistant.core.contracts import AGENT_EVENT_ADAPTER, AgentEvent, EventSink
from assistant.observability.context import trace_ids
from assistant.observability.redaction import redact_event

logger = logging.getLogger(__name__)


class JsonlTracer:
    def __init__(self, directory: Path, *, retention_days: int = 14) -> None:
        self._directory = directory
        self._retention = timedelta(days=max(retention_days, 1))
        self._last_prune = 0.0
        self._directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, task_id: str) -> Path:
        return self._directory / f"{task_id}.jsonl"

    def prune(self, cutoff: datetime | None = None) -> int:
        """Удаляет трейсы старше ``cutoff``; возвращает число файлов."""
        threshold = (cutoff or datetime.now(UTC)).timestamp()
        removed = 0
        for path in self._directory.glob("*.jsonl"):
            try:
                if path.stat().st_mtime < threshold:
                    path.unlink()
                    removed += 1
            except OSError:
                logger.warning("Не удалось удалить старый трейс %s", path.name)
        return removed

    def _prune_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_prune < 3600:
            return
        self._last_prune = now
        self.prune(datetime.now(UTC) - self._retention)

    async def handle(self, event: AgentEvent) -> None:
        record = redact_event(event)
        trace_id, span_id = trace_ids()
        if trace_id:
            record["trace_id"] = trace_id
        if span_id:
            record["span_id"] = span_id
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        await asyncio.to_thread(self._append, self.path_for(event.task_id), line)
        self._prune_if_due()

    @staticmethod
    def _append(path: Path, line: str) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_trace(path: Path) -> list[AgentEvent]:
    with path.open(encoding="utf-8") as f:
        return [AGENT_EVENT_ADAPTER.validate_json(line) for line in f if line.strip()]


class EventBroadcaster:
    def __init__(self, sinks: Iterable[EventSink] = ()) -> None:
        self._sinks = list(sinks)

    def add(self, sink: EventSink) -> None:
        self._sinks.append(sink)

    async def publish(self, event: AgentEvent) -> None:
        for sink in self._sinks:
            await sink.handle(event)
