from __future__ import annotations

import asyncio
from collections.abc import Iterable
from pathlib import Path

from assistant.core.contracts import AGENT_EVENT_ADAPTER, AgentEvent, EventSink


class JsonlTracer:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, task_id: str) -> Path:
        return self._directory / f"{task_id}.jsonl"

    async def handle(self, event: AgentEvent) -> None:
        line = AGENT_EVENT_ADAPTER.dump_json(event).decode("utf-8")
        await asyncio.to_thread(self._append, self.path_for(event.task_id), line)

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
