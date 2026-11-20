from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from assistant.core.contracts import Message

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""


class SqliteSessionStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(_SCHEMA)

    async def load(self, session_id: str) -> list[Message]:
        return await asyncio.to_thread(self._load, session_id)

    async def append(self, session_id: str, messages: Sequence[Message]) -> None:
        await asyncio.to_thread(self._append, session_id, list(messages))

    async def clear(self, session_id: str) -> None:
        await asyncio.to_thread(self._clear, session_id)

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _load(self, session_id: str) -> list[Message]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
        return [Message.model_validate_json(str(row[0])) for row in rows]

    def _append(self, session_id: str, messages: list[Message]) -> None:
        with self._connection() as conn:
            conn.executemany(
                "INSERT INTO messages (session_id, payload) VALUES (?, ?)",
                [(session_id, m.model_dump_json()) for m in messages],
            )

    def _clear(self, session_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))


class InMemorySessionStore:
    def __init__(self) -> None:
        self._data: dict[str, list[Message]] = {}

    async def load(self, session_id: str) -> list[Message]:
        return [m.model_copy(deep=True) for m in self._data.get(session_id, [])]

    async def append(self, session_id: str, messages: Sequence[Message]) -> None:
        self._data.setdefault(session_id, []).extend(m.model_copy(deep=True) for m in messages)

    async def clear(self, session_id: str) -> None:
        self._data.pop(session_id, None)
