from pathlib import Path

import pytest

from assistant.core.contracts import Message, SessionStore, ToolCall
from assistant.harness import InMemorySessionStore, SqliteSessionStore


@pytest.fixture(params=["sqlite", "memory"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> SessionStore:
    if request.param == "sqlite":
        return SqliteSessionStore(tmp_path / "data" / "sessions.db")
    return InMemorySessionStore()


async def test_roundtrip_keeps_order_and_tool_calls(store: SessionStore) -> None:
    messages = [
        Message.user("Прочитай README"),
        Message.assistant("", [ToolCall(id="c1", name="read_file", arguments={"path": "README"})]),
        Message.tool("c1", "Привет"),
        Message.assistant("В README написано «Привет»"),
    ]

    await store.append("s1", messages[:2])
    await store.append("s1", messages[2:])

    assert await store.load("s1") == messages


async def test_sessions_are_isolated(store: SessionStore) -> None:
    await store.append("a", [Message.user("для a")])
    await store.append("b", [Message.user("для b")])

    assert [m.content for m in await store.load("a")] == ["для a"]
    assert await store.load("unknown") == []


async def test_clear(store: SessionStore) -> None:
    await store.append("s1", [Message.user("x")])

    await store.clear("s1")

    assert await store.load("s1") == []


async def test_sqlite_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    await SqliteSessionStore(path).append("s1", [Message.user("до перезапуска")])

    reopened = SqliteSessionStore(path)

    assert [m.content for m in await reopened.load("s1")] == ["до перезапуска"]
