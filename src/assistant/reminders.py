from __future__ import annotations

import asyncio
import logging
import sqlite3
from calendar import monthrange
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel

Channel = Literal["console", "telegram"]
Repeat = Literal["once", "daily", "weekly", "monthly", "interval"]

_RETRY_SECONDS = 60
_LEASE_SECONDS = 60
_DELIVERY_TIMEOUT = 15
_POLL_SECONDS = 1.0
_SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (
    id TEXT PRIMARY KEY,
    group_id TEXT NOT NULL,
    destination TEXT NOT NULL,
    payload TEXT NOT NULL,
    next_at REAL NOT NULL,
    available_at REAL NOT NULL DEFAULT 0,
    lease_until REAL NOT NULL DEFAULT 0,
    claim TEXT
)
"""

logger = logging.getLogger(__name__)


class Reminder(BaseModel):
    id: str
    message: str
    channel: Channel
    starts_at: AwareDatetime
    timezone: str
    repeat: Repeat
    interval_minutes: int | None = None

    def next_after(self, now: datetime) -> datetime | None:
        if self.repeat == "once":
            return None
        if self.repeat == "interval":
            assert self.interval_minutes is not None
            interval = timedelta(minutes=self.interval_minutes)
            return self.starts_at + interval * max(0, (now - self.starts_at) // interval + 1)

        zone = ZoneInfo(self.timezone)
        start = self.starts_at.astimezone(zone)
        today = now.astimezone(zone).date()
        if self.repeat == "monthly":
            offset = (today.year - start.year) * 12 + today.month - start.month
            step = 1
        else:
            step = 7 if self.repeat == "weekly" else 1
            offset = (today - start.date()).days // step
        offset = max(offset, 0)
        occurrence = self._calendar_occurrence(start, offset, step)
        if occurrence <= now:
            occurrence = self._calendar_occurrence(start, offset + 1, step)
        return occurrence

    def _calendar_occurrence(self, start: datetime, offset: int, step: int) -> datetime:
        if self.repeat == "monthly":
            year, month = divmod(start.year * 12 + start.month - 1 + offset, 12)
            month += 1
            day = date(year, month, min(start.day, monthrange(year, month)[1]))
        else:
            day = start.date() + timedelta(days=offset * step)
        return datetime.combine(day, start.timetz()).astimezone(UTC)

    def describe(self, next_at: datetime) -> dict[str, str | int | None]:
        return {
            "id": self.id,
            "message": self.message,
            "channel": self.channel,
            "next_at": next_at.astimezone(ZoneInfo(self.timezone)).isoformat(timespec="seconds"),
            "timezone": self.timezone,
            "repeat": self.repeat,
            "interval_minutes": self.interval_minutes,
        }


@dataclass(frozen=True)
class ReminderDelivery:
    destination: str
    send: Callable[[str], Awaitable[None]]


type ScheduledDelivery = tuple[Reminder, datetime]


def _decode_delivery(payload: str, next_at: float) -> ScheduledDelivery:
    return Reminder.model_validate_json(payload), datetime.fromtimestamp(next_at, UTC)


class ReminderStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(_SCHEMA)
            columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(reminders)")}
            if "group_id" not in columns:
                conn.execute("ALTER TABLE reminders ADD COLUMN group_id TEXT")
                conn.execute("UPDATE reminders SET group_id = id")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS reminders_due ON reminders (destination, next_at)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS reminders_group ON reminders (group_id)")

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def add(
        self, group_id: str, deliveries: Sequence[tuple[Reminder, str]]
    ) -> list[ScheduledDelivery]:
        destinations = [destination for _, destination in deliveries]
        placeholders = ",".join("?" for _ in destinations)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT 1 FROM reminders WHERE group_id = ? LIMIT 1", (group_id,)
            ).fetchone()
            if existing is None:
                conn.executemany(
                    "INSERT INTO reminders (id, group_id, destination, payload, next_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            f"{group_id}:{reminder.channel}",
                            group_id,
                            destination,
                            reminder.model_dump_json(),
                            reminder.starts_at.timestamp(),
                        )
                        for reminder, destination in deliveries
                    ],
                )
            rows = conn.execute(
                "SELECT payload, next_at FROM reminders WHERE group_id = ? "
                f"AND destination IN ({placeholders}) ORDER BY next_at, id",
                (group_id, *destinations),
            ).fetchall()
        return [_decode_delivery(str(payload), float(next_at)) for payload, next_at in rows]

    def list(
        self, destinations: tuple[str, ...], offset: int, limit: int
    ) -> list[list[ScheduledDelivery]]:
        placeholders = ",".join("?" for _ in destinations)
        with self._connection() as conn:
            rows = conn.execute(
                "WITH groups AS (SELECT group_id, MIN(next_at) AS due FROM reminders "
                f"WHERE destination IN ({placeholders}) GROUP BY group_id "
                "ORDER BY due, group_id LIMIT ? OFFSET ?) "
                "SELECT r.group_id, r.payload, r.next_at FROM groups "
                "JOIN reminders AS r USING (group_id) "
                f"WHERE r.destination IN ({placeholders}) "
                "ORDER BY groups.due, r.group_id, r.next_at, r.id",
                (*destinations, limit, offset, *destinations),
            ).fetchall()
        groups: dict[str, list[ScheduledDelivery]] = {}
        for group_id, payload, next_at in rows:
            groups.setdefault(str(group_id), []).append(
                _decode_delivery(str(payload), float(next_at))
            )
        return list(groups.values())

    def cancel(self, reminder_id: str, destinations: tuple[str, ...]) -> bool:
        placeholders = ",".join("?" for _ in destinations)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            authorized = conn.execute(
                f"SELECT 1 FROM reminders WHERE group_id = ? AND destination IN ({placeholders})",
                (reminder_id, *destinations),
            ).fetchone()
            if authorized is None:
                return False
            conn.execute("DELETE FROM reminders WHERE group_id = ?", (reminder_id,))
            return True

    def claim(
        self, destinations: tuple[str, ...], now: float, token: str
    ) -> tuple[str, Reminder] | None:
        placeholders = ",".join("?" for _ in destinations)
        with self._connection() as conn:
            row = conn.execute(
                "UPDATE reminders SET claim = ?, lease_until = ? WHERE id = ("
                f"SELECT id FROM reminders WHERE destination IN ({placeholders}) "
                "AND next_at <= ? AND available_at <= ? AND lease_until <= ? "
                "ORDER BY next_at, id LIMIT 1) RETURNING id, payload",
                (token, now + _LEASE_SECONDS, *destinations, now, now, now),
            ).fetchone()
        return (str(row[0]), Reminder.model_validate_json(str(row[1]))) if row else None

    def complete(
        self, delivery_id: str, token: str, next_at: datetime | None, retry_at: float | None
    ) -> None:
        with self._connection() as conn:
            if retry_at is not None:
                conn.execute(
                    "UPDATE reminders SET available_at = ?, lease_until = 0, claim = NULL "
                    "WHERE id = ? AND claim = ?",
                    (retry_at, delivery_id, token),
                )
            elif next_at is None:
                conn.execute(
                    "DELETE FROM reminders WHERE id = ? AND claim = ?", (delivery_id, token)
                )
            else:
                conn.execute(
                    "UPDATE reminders SET next_at = ?, available_at = 0, lease_until = 0, "
                    "claim = NULL WHERE id = ? AND claim = ?",
                    (next_at.timestamp(), delivery_id, token),
                )


class ReminderService:
    def __init__(
        self, store: ReminderStore, deliveries: Mapping[Channel, ReminderDelivery], timezone: str
    ) -> None:
        self.store = store
        self.deliveries = dict(deliveries)
        self.timezone = ZoneInfo(timezone)
        self.destinations = tuple(delivery.destination for delivery in self.deliveries.values())
        self._wake = asyncio.Event()
        self._running = False
        self._worker: asyncio.Task[None] | None = None

    async def add(
        self, reminder: Reminder, channels: tuple[Channel, ...]
    ) -> list[ScheduledDelivery]:
        deliveries = [
            (reminder.model_copy(update={"channel": channel}), self.deliveries[channel].destination)
            for channel in channels
        ]
        result = await asyncio.to_thread(self.store.add, reminder.id, deliveries)
        self._wake.set()
        return result

    def start(self) -> None:
        if self._worker is None:
            self._running = True
            self._worker = asyncio.create_task(self._run(), name="reminders")

    async def stop(self) -> None:
        if self._worker is not None:
            self._running = False
            self._wake.set()
            await self._worker
            self._worker = None

    async def _run(self) -> None:
        while self._running:
            self._wake.clear()
            try:
                if await self.deliver_next():
                    continue
            except sqlite3.Error:
                logger.exception("Сбой хранилища напоминаний")
            if self._running:
                try:
                    await asyncio.wait_for(self._wake.wait(), _POLL_SECONDS)
                except TimeoutError:
                    pass

    async def deliver_next(self) -> bool:
        token = uuid4().hex
        now = datetime.now(UTC)
        delivery = await asyncio.to_thread(
            self.store.claim, self.destinations, now.timestamp(), token
        )
        if delivery is None:
            return False
        delivery_id, reminder = delivery
        next_at = None
        retry_at = None
        try:
            async with asyncio.timeout(_DELIVERY_TIMEOUT):
                await self.deliveries[reminder.channel].send(f"🔔 Напоминание\n{reminder.message}")
        except Exception as exc:
            logger.warning("Напоминание %s: ошибка доставки (%s)", reminder.id, type(exc).__name__)
            retry_at = datetime.now(UTC).timestamp() + _RETRY_SECONDS
        else:
            try:
                next_at = reminder.next_after(datetime.now(UTC))
            except (OverflowError, ValueError):
                logger.warning("Напоминание %s: следующая дата вне диапазона", reminder.id)
        await asyncio.to_thread(self.store.complete, delivery_id, token, next_at, retry_at)
        return True
