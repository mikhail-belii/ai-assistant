import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from assistant.core.context import LLMSummarizer
from assistant.core.contracts import (
    GenerationSettings,
    LLMClient,
    LLMResponse,
    Message,
    ToolSpec,
    Usage,
)
from assistant.core.runtime import AgentRuntime
from assistant.interfaces import ChatState, CommandHandler
from assistant.observability import current_call_purpose
from assistant.observability.metrics import record_usage
from assistant.observability.usage import UsageEvent, UsageStore, get_usage_store, set_usage_store


class _Prompter:
    def __init__(self) -> None:
        self.said: list[str] = []

    async def say(self, text: str) -> None:
        self.said.append(text)

    async def ask(self, question: str, *, secret: bool = False, default: str | None = None) -> str:
        return ""


def test_usage_store_aggregates_tokens_and_purges(tmp_path: Path) -> None:
    store = UsageStore(tmp_path / "usage.db", retention_days=1)
    now = datetime.now(UTC)
    store.record(
        UsageEvent(
            task_id="task-1",
            at=now,
            model="fake",
            input_tokens=100,
            output_tokens=20,
            cached_tokens=5,
            purpose="agent",
            cost_usd=0.001,
        )
    )
    store.record(
        UsageEvent(
            task_id="task-1",
            at=now,
            model="fake",
            output_tokens=10,
            purpose="summary",
        )
    )
    store.record(UsageEvent(task_id="task-2", at=now, purpose="agent"))

    totals = store.totals_since(now - timedelta(minutes=1))
    assert totals.events == 3
    assert totals.tokens == 130
    assert totals.input_tokens == 100
    assert totals.output_tokens == 30
    assert totals.cached_tokens == 5
    assert totals.cost_usd == pytest.approx(0.001)
    assert store.cost_by_model_since(now - timedelta(minutes=1)) == [("fake", 0.001)]

    by_purpose = store.tokens_by_purpose_since(now - timedelta(minutes=1))
    assert by_purpose == {"agent": 120, "summary": 10}
    assert store.top_tasks_since(now - timedelta(minutes=1)) == [("task-1", 130), ("task-2", 0)]

    old = UsageEvent(task_id="old", at=now - timedelta(days=10))
    store.record(old)
    assert store.purge_before(now - timedelta(days=2)) == 1
    assert store.totals_since(now - timedelta(days=30)).events == 3


def test_old_database_keeps_cost_and_drops_legacy_source(tmp_path: Path) -> None:
    path = tmp_path / "usage.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE usage_events (
                task_id TEXT NOT NULL, at TEXT NOT NULL, model TEXT NOT NULL,
                provider TEXT NOT NULL, input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL, cost_source TEXT NOT NULL,
                source TEXT NOT NULL, interface TEXT NOT NULL, purpose TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO usage_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "task-1",
                datetime.now(UTC).isoformat(),
                "fake",
                "local",
                10,
                5,
                0,
                0.5,
                "pricing.toml",
                "owner",
                "cli",
                "agent",
            ),
        )

    store = UsageStore(path)
    totals = store.totals_since(datetime.now(UTC) - timedelta(minutes=1))
    assert totals.tokens == 15
    assert totals.cost_usd == pytest.approx(0.5)
    with sqlite3.connect(path) as connection:
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(usage_events)").fetchall()
        }
    assert "cost_usd" in columns
    assert "cost_source" not in columns


def test_old_database_without_cost_column_gets_zero_cost(tmp_path: Path) -> None:
    path = tmp_path / "usage.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE usage_events (
                task_id TEXT NOT NULL, at TEXT NOT NULL, model TEXT NOT NULL,
                provider TEXT NOT NULL, input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL,
                source TEXT NOT NULL, interface TEXT NOT NULL, purpose TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO usage_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "task-1",
                datetime.now(UTC).isoformat(),
                "fake",
                "local",
                10,
                5,
                0,
                "owner",
                "cli",
                "agent",
            ),
        )

    store = UsageStore(path)
    totals = store.totals_since(datetime.now(UTC) - timedelta(minutes=1))

    assert totals.tokens == 15
    assert totals.cost_usd == 0
    with sqlite3.connect(path) as connection:
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(usage_events)").fetchall()
        }
    assert "cost_usd" in columns


def test_record_usage_stores_cost(tmp_path: Path) -> None:
    store = UsageStore(tmp_path / "usage.db")
    set_usage_store(store)

    record_usage(
        task_id="task-1",
        usage=Usage(input_tokens=7, output_tokens=3, cached_tokens=1, cost_usd=0.0002),
        model="fake",
        provider="local",
        purpose="agent",
        source="owner",
        interface="cli",
    )

    event = store.totals_since(datetime.now(UTC) - timedelta(minutes=1))
    assert event.tokens == 10
    assert event.cached_tokens == 1
    assert event.cost_usd == pytest.approx(0.0002)
    with sqlite3.connect(store.path()) as connection:
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(usage_events)").fetchall()
        }
    assert "cost_usd" in columns


async def test_usage_command_reads_local_store(tmp_path: Path) -> None:
    store = UsageStore(tmp_path / "usage.db")
    store.record(
        UsageEvent(
            task_id="task-1",
            model="fake",
            input_tokens=10,
            output_tokens=5,
            purpose="agent",
            cost_usd=0.0015,
        )
    )
    set_usage_store(store)
    assert get_usage_store() is store

    commands = CommandHandler(cast("AgentRuntime", object()))
    io = _Prompter()
    await commands.handle("/usage today", ChatState(session_id="s"), io)

    output = "\n".join(io.said)
    assert "Токены за today: 15" in output
    assert "input 10" in output
    assert "Стоимость за today: $0.001500" in output
    assert "По моделям: fake $0.001500" in output


async def test_summary_keeps_separate_purpose_and_model() -> None:
    seen_purposes: list[str] = []

    class RecordingClient:
        async def complete(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSpec],
            settings: GenerationSettings,
        ) -> LLMResponse:
            del messages, tools, settings
            seen_purposes.append(current_call_purpose())
            return LLMResponse(
                message=Message.assistant("сводка"),
                usage=Usage(input_tokens=10),
                model="summary-model",
            )

    summarizer = LLMSummarizer(
        cast("LLMClient", RecordingClient()), GenerationSettings(model="summary-model")
    )
    result = await summarizer.summarize("", [])

    assert result.model == "summary-model"
    assert seen_purposes == ["summary"]
