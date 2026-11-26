"""Локальный офлайн-учёт токенов (fallback вместо Phoenix API)."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from assistant.config import Settings

logger = logging.getLogger(__name__)

_COLUMNS = (
    "task_id",
    "at",
    "model",
    "provider",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "source",
    "interface",
    "purpose",
)


@dataclass(frozen=True, slots=True)
class UsageEvent:
    task_id: str
    at: datetime = field(default_factory=lambda: datetime.now(UTC))
    model: str = ""
    provider: str = "unknown"
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    source: str = "owner"
    interface: str = "cli"
    purpose: str = "agent"

    @property
    def tokens(self) -> int:
        """Основной счётчик: input + output (cached показывается отдельно)."""
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class UsageTotals:
    events: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class UsageStore:
    """Небольшая SQLite-таблица ``usage_events`` для локальных отчётов по токенам."""

    def __init__(self, path: Path, *, retention_days: int = 30) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._retention = timedelta(days=max(retention_days, 1))
        self._lock = threading.Lock()
        self._last_purge = 0.0
        with self._connect() as connection:
            connection.execute(self._create_sql("usage_events"))
            self._migrate_legacy_cost_columns(connection)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS usage_events_at ON usage_events(at)"
            )

    @staticmethod
    def _create_sql(table: str) -> str:
        return f"""
            CREATE TABLE IF NOT EXISTS {table} (
                task_id TEXT NOT NULL,
                at TEXT NOT NULL,
                model TEXT NOT NULL,
                provider TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cached_tokens INTEGER NOT NULL,
                source TEXT NOT NULL,
                interface TEXT NOT NULL,
                purpose TEXT NOT NULL
            )
        """

    @staticmethod
    def _migrate_legacy_cost_columns(connection: sqlite3.Connection) -> None:
        """Убирает устаревшие колонки стоимости, если БД создана старой версией."""
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(usage_events)").fetchall()
        }
        if "cost_usd" in columns or "cost_source" in columns:
            connection.executescript(_MIGRATION_SQL)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, check_same_thread=False)

    def record(self, event: UsageEvent) -> None:
        placeholders = ", ".join("?" for _ in _COLUMNS)
        with self._lock, self._connect() as connection:
            connection.execute(
                f"INSERT INTO usage_events ({', '.join(_COLUMNS)}) VALUES ({placeholders})",
                (
                    event.task_id,
                    event.at.astimezone(UTC).isoformat(),
                    event.model,
                    event.provider,
                    event.input_tokens,
                    event.output_tokens,
                    event.cached_tokens,
                    event.source,
                    event.interface,
                    event.purpose,
                ),
            )
        now = time.monotonic()
        if now - self._last_purge >= 86_400:
            self._last_purge = now
            self.purge_before(datetime.now(UTC) - self._retention)

    def totals_since(self, since: datetime) -> UsageTotals:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(input_tokens), 0),
                       COALESCE(SUM(output_tokens), 0), COALESCE(SUM(cached_tokens), 0)
                FROM usage_events WHERE at >= ?
                """,
                (since.astimezone(UTC).isoformat(),),
            ).fetchone()
        if row is None:
            return UsageTotals()
        return UsageTotals(
            events=int(row[0]),
            input_tokens=int(row[1]),
            output_tokens=int(row[2]),
            cached_tokens=int(row[3]),
        )

    def tokens_by_purpose_since(self, since: datetime) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT purpose, COALESCE(SUM(input_tokens + output_tokens), 0)
                FROM usage_events WHERE at >= ? GROUP BY purpose
                """,
                (since.astimezone(UTC).isoformat(),),
            ).fetchall()
        return {str(purpose): int(tokens) for purpose, tokens in rows}

    def top_tasks_since(self, since: datetime, limit: int = 5) -> list[tuple[str, int]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT task_id, COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens
                FROM usage_events WHERE at >= ?
                GROUP BY task_id ORDER BY tokens DESC LIMIT ?
                """,
                (since.astimezone(UTC).isoformat(), max(limit, 1)),
            ).fetchall()
        return [(str(task_id), int(tokens)) for task_id, tokens in rows]

    def purge_before(self, cutoff: datetime) -> int:
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM usage_events WHERE at < ?",
                (cutoff.astimezone(UTC).isoformat(),),
            )
            return cursor.rowcount

    def path(self) -> Path:
        return self._path


_MIGRATION_SQL = """
    CREATE TABLE usage_events_new (
        task_id TEXT NOT NULL,
        at TEXT NOT NULL,
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        input_tokens INTEGER NOT NULL,
        output_tokens INTEGER NOT NULL,
        cached_tokens INTEGER NOT NULL,
        source TEXT NOT NULL,
        interface TEXT NOT NULL,
        purpose TEXT NOT NULL
    );
    INSERT INTO usage_events_new (
        task_id, at, model, provider, input_tokens, output_tokens,
        cached_tokens, source, interface, purpose
    )
    SELECT task_id, at, model, provider, input_tokens, output_tokens,
           cached_tokens, source, interface, purpose
    FROM usage_events;
    DROP TABLE usage_events;
    ALTER TABLE usage_events_new RENAME TO usage_events;
"""

_store: UsageStore | None = None


def set_usage_store(store: UsageStore | None) -> None:
    global _store
    _store = store


def configure_usage_store(settings: Settings) -> None:
    global _store
    _store = UsageStore(
        settings.resolved_data_dir() / "usage.db",
        retention_days=settings.usage_retention_days,
    )


def get_usage_store() -> UsageStore | None:
    return _store
