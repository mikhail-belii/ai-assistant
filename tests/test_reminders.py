import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

import pytest

from assistant import reminders
from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import (
    RunFinished,
    Task,
    ToolCallFinished,
    ToolCallStarted,
    ToolContext,
    ToolError,
)
from assistant.harness import InMemorySessionStore
from assistant.interfaces.cli import ConsoleRenderer
from assistant.reminders import Channel, Reminder, ReminderDelivery, ReminderService, ReminderStore
from assistant.testing import FakeLLMClient, call, reply_text, reply_tool_calls
from assistant.tools_builtin.reminders import (
    CancelReminderArgs,
    CancelReminderTool,
    CreateReminderArgs,
    CreateReminderTool,
    ListRemindersArgs,
    ListRemindersTool,
)


def test_calendar_recurrence_preserves_local_time_and_original_month_day() -> None:
    monthly = Reminder(
        id="calendar",
        message="Отчёт",
        channel="console",
        timezone="Asia/Tomsk",
        starts_at=datetime(2026, 1, 31, 2, tzinfo=UTC),
        repeat="monthly",
    )
    february = datetime(2026, 2, 28, 2, tzinfo=UTC)
    assert monthly.next_after(monthly.starts_at) == february
    assert monthly.next_after(february) == datetime(2026, 3, 31, 2, tzinfo=UTC)

    daily = Reminder(
        id="dst",
        message="Отчёт",
        channel="console",
        timezone="America/New_York",
        starts_at=datetime(2026, 3, 7, 14, tzinfo=UTC),
        repeat="daily",
    )
    assert daily.next_after(daily.starts_at) == datetime(2026, 3, 8, 13, tzinfo=UTC)

    interval = daily.model_copy(update={"repeat": "interval", "interval_minutes": 30})
    assert interval.next_after(daily.starts_at + timedelta(minutes=74)) == (
        daily.starts_at + timedelta(minutes=90)
    )


@pytest.mark.parametrize(
    ("origin", "selected", "expected"),
    [
        ("cli", None, "console"),
        ("telegram", None, "telegram"),
        ("telegram", "console", "console"),
        ("cli", "both", "both"),
    ],
)
async def test_runtime_delivers_reminder_created_via_tool(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    origin: str,
    selected: Channel | Literal["both"] | None,
    expected: str,
) -> None:
    received: list[tuple[Channel, str]] = []
    sent = asyncio.Event()

    async def send(channel: Channel, text: str) -> None:
        received.append((channel, text))
        if len(received) == (2 if expected == "both" else 1):
            sent.set()

    async def console(text: str) -> None:
        await send("console", text)

    async def telegram(text: str) -> None:
        await send("telegram", text)

    llm = FakeLLMClient(
        [
            reply_tool_calls(
                call("create_reminder", message="Позвонить", delay_seconds=1, channel=selected)
            ),
            reply_text("Запланировано"),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(
            llm=llm,
            session_store=InMemorySessionStore(),
            reminder_deliveries={
                "console": ReminderDelivery("test:console", console),
                "telegram": ReminderDelivery("test:telegram", telegram),
            },
        ),
    )
    async with runtime:
        handle = await runtime.submit(
            Task(text="Напомни позвонить через секунду", interface=origin)
        )
        events = [event async for event in handle.events()]
        await asyncio.wait_for(sent.wait(), timeout=5)
    final = events[-1]
    assert isinstance(final, RunFinished) and final.answer == "Запланировано"
    event = next(event for event in events if isinstance(event, ToolCallFinished))
    confirmation = event.result.content.splitlines()
    assert not event.result.is_error
    assert confirmation[:2] == ["Напоминание запланировано", "«Позвонить»"]
    channel_labels = {
        "console": "в консоль",
        "telegram": "в Telegram",
        "both": "в консоль и в Telegram",
    }
    assert confirmation[2].endswith(f" — {channel_labels[expected]}")
    assert confirmation[3:] == ["Без повтора"]
    if origin == "cli":
        renderer = ConsoleRenderer()
        for event in events:
            if isinstance(event, (ToolCallStarted, ToolCallFinished, RunFinished)):
                renderer.show(event)
        output = capsys.readouterr().out
        assert "Ассистент: Запланировано" in output
        assert "create_reminder" not in output
        assert "[результат инструмента" not in output
    channels = ["console", "telegram"] if expected == "both" else [expected]
    assert sorted(received) == [(channel, "🔔 Напоминание\nПозвонить") for channel in channels]


async def test_reminder_storage_restarts_retries_and_claims_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "reminders.db"
    now = datetime.now(UTC)
    reminder = Reminder(
        id="persistent",
        message="Проверить",
        channel="telegram",
        timezone="Asia/Tomsk",
        starts_at=now - timedelta(days=2, minutes=10),
        repeat="daily",
    )
    await asyncio.to_thread(ReminderStore(path).add, reminder.id, [(reminder, "telegram:123")])
    calls: list[str] = []

    async def send(text: str) -> None:
        calls.append(text)
        if len(calls) == 1:
            raise ConnectionError("offline")

    receiver: dict[Channel, ReminderDelivery] = {"telegram": ReminderDelivery("telegram:123", send)}
    unrelated = ReminderService(
        ReminderStore(path), {"telegram": ReminderDelivery("telegram:999", send)}, "Asia/Tomsk"
    )
    assert not await unrelated.deliver_next()

    monkeypatch.setattr(reminders, "_RETRY_SECONDS", 0)
    first = ReminderService(ReminderStore(path), receiver, "Asia/Tomsk")
    second = ReminderService(ReminderStore(path), receiver, "Asia/Tomsk")
    assert await first.deliver_next()
    assert sorted(await asyncio.gather(first.deliver_next(), second.deliver_next())) == [
        False,
        True,
    ]
    assert len(calls) == 2
    pending = await asyncio.to_thread(first.store.list, first.destinations, 0, 10)
    assert pending == [[(reminder, reminder.next_after(now))]]


async def test_reminder_tools_validate_list_and_cancel(tmp_path: Path) -> None:
    async def send(text: str) -> None:
        pytest.fail("Future reminder must not be delivered in this test")

    service = ReminderService(
        ReminderStore(tmp_path / "test.db"),
        {"console": ReminderDelivery("console", send)},
        "Asia/Tomsk",
    )
    context = ToolContext(task=Task(text="Напомни"), workdir=tmp_path)
    create = CreateReminderTool(service)
    for args in (
        CreateReminderArgs(message="текст"),
        CreateReminderArgs(message="текст", delay_seconds=60, repeat="interval"),
        CreateReminderArgs(message="текст", delay_seconds=60, channel="telegram"),
        CreateReminderArgs(message="текст", delay_seconds=60, channel="both"),
        CreateReminderArgs(message="текст", at="2000-05-01T13:00"),
    ):
        with pytest.raises(ToolError):
            await create.run(args, context)
    year = datetime.now(UTC).year + 1
    request = CreateReminderArgs(message="Чай", at=f"{year}-01-10T02:00:00Z", repeat="weekly")
    created = await create.run(request, context)
    assert await create.run(request, context) == created
    assert created.content == (
        f"Напоминание запланировано\n«Чай»\n10.01.{year} в 09:00 — в консоль\n"
        "Повтор — каждую неделю"
    )
    items = await ListRemindersTool(service).run(ListRemindersArgs(), context)
    [data] = cast(list[dict[str, str]], json.loads(items.content)["reminders"])
    assert data["timezone"] == "Asia/Tomsk" and data["next_at"].endswith("+07:00")
    assert data["id"] not in created.content
    await CancelReminderTool(service).run(CancelReminderArgs(reminder_id=data["id"]), context)
    items = await ListRemindersTool(service).run(ListRemindersArgs(), context)
    assert not json.loads(items.content)["reminders"]
    autonomous = ToolContext(task=Task(text="Напомни", source="autonomous"), workdir=tmp_path)
    with pytest.raises(ToolError, match="только владелец"):
        await create.run(request, autonomous)


async def test_both_channels_retry_independently_and_cancel_as_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[Channel] = []

    async def console(text: str) -> None:
        attempts.append("console")

    async def telegram(text: str) -> None:
        attempts.append("telegram")
        if attempts.count("telegram") == 1:
            raise ConnectionError("offline")

    service = ReminderService(
        ReminderStore(tmp_path / "test.db"),
        {
            "console": ReminderDelivery("console", console),
            "telegram": ReminderDelivery("telegram:42", telegram),
        },
        "Asia/Tomsk",
    )
    reminder = Reminder(
        id="0123456789ab",
        channel="console",
        message="Отчёт",
        timezone="Asia/Tomsk",
        starts_at=datetime.now(UTC) - timedelta(minutes=1),
        repeat="daily",
    )
    await service.add(reminder, ("console", "telegram"))
    monkeypatch.setattr(reminders, "_RETRY_SECONDS", 0)
    for _ in range(3):
        assert await service.deliver_next()
    assert not await service.deliver_next()
    assert attempts == ["console", "telegram", "telegram"]

    context = ToolContext(task=Task(text="Напомни"), workdir=tmp_path)
    listed = await ListRemindersTool(service).run(ListRemindersArgs(), context)
    entries = json.loads(listed.content)["reminders"]
    assert len(entries) == 1 and entries[0]["channel"] == "both"
    assert set(entries[0]["deliveries"]) == {"console", "telegram"}
    await CancelReminderTool(service).run(CancelReminderArgs(reminder_id=reminder.id), context)
    assert await asyncio.to_thread(service.store.list, service.destinations, 0, 10) == []


async def test_legacy_single_channel_reminder_survives_schema_migration(tmp_path: Path) -> None:
    path = tmp_path / "reminders.db"
    reminder = Reminder(
        id="aabbccddeeff",
        channel="console",
        message="Старое",
        timezone="Asia/Tomsk",
        starts_at=datetime.now(UTC) - timedelta(minutes=1),
        repeat="once",
    )
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE reminders (id TEXT PRIMARY KEY, destination TEXT NOT NULL, "
            "payload TEXT NOT NULL, next_at REAL NOT NULL, available_at REAL NOT NULL DEFAULT 0, "
            "lease_until REAL NOT NULL DEFAULT 0, claim TEXT)"
        )
        conn.execute(
            "INSERT INTO reminders (id, destination, payload, next_at) VALUES (?, ?, ?, ?)",
            (reminder.id, "console", reminder.model_dump_json(), reminder.starts_at.timestamp()),
        )
    received: list[str] = []

    async def send(text: str) -> None:
        received.append(text)

    service = ReminderService(
        ReminderStore(path), {"console": ReminderDelivery("console", send)}, "Asia/Tomsk"
    )
    assert await asyncio.to_thread(service.store.list, service.destinations, 0, 1) == [
        [(reminder, reminder.starts_at)]
    ]
    assert await service.deliver_next()
    assert not await service.deliver_next()
    assert received == ["🔔 Напоминание\nСтарое"]
