"""Каталог сессий по проектам.

Сессии диалога хранятся в ``sessions.db`` по строковому идентификатору. Чтобы
поддержать сессии «по проекту», продолжение и возобновление, рядом лежит лёгкий
JSON-индекс: какой сессии принадлежит какой рабочий каталог, заголовок (первое
сообщение) и время последней активности. Индекс не заменяет историю — только
описывает её.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4


@dataclass
class SessionEntry:
    id: str
    workdir: str
    title: str = ""
    created: str = ""
    updated: str = ""
    model: str | None = None


def _text(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    return value if isinstance(value, str) else ""


class SessionIndex:
    """JSON-индекс сессий в каталоге данных ассистента."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._entries: list[SessionEntry] = []
        self._load()

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        sessions = cast(dict[str, Any], raw).get("sessions", [])
        if not isinstance(sessions, list):
            return
        for item in cast(list[Any], sessions):
            if not isinstance(item, dict):
                continue
            record = cast(dict[str, Any], item)
            session_id = record.get("id")
            workdir = record.get("workdir")
            if not isinstance(session_id, str) or not isinstance(workdir, str):
                continue
            model_value = record.get("model")
            model = model_value if isinstance(model_value, str) and model_value else None
            self._entries.append(
                SessionEntry(
                    id=session_id,
                    workdir=workdir,
                    title=_text(record, "title"),
                    created=_text(record, "created"),
                    updated=_text(record, "updated"),
                    model=model,
                )
            )

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"sessions": [asdict(entry) for entry in self._entries]}
        temporary = self._path.with_name(self._path.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self._path)

    def empty(self) -> bool:
        return not self._entries

    def get(self, session_id: str) -> SessionEntry | None:
        return next((entry for entry in self._entries if entry.id == session_id), None)

    def _sorted(self, workdir: str, key: Callable[[SessionEntry], str]) -> list[SessionEntry]:
        items = [
            (position, entry)
            for position, entry in enumerate(self._entries)
            if entry.workdir == workdir
        ]
        # При совпадении времени (на Windows часы бывают грубее микросекунды)
        # порядок задаёт вставка.
        items.sort(key=lambda item: (key(item[1]), item[0]), reverse=True)
        return [entry for _, entry in items]

    def entries(self, workdir: str) -> list[SessionEntry]:
        """Чаты каталога в стабильном порядке: созданные позже выше.

        Порядок не зависит от активности, поэтому номера в ``/chats`` не
        меняются после переключения: выбранный чат остаётся на своём месте.
        """
        return self._sorted(workdir, lambda entry: entry.created)

    def latest(self, workdir: str) -> SessionEntry | None:
        """Последний активный чат каталога — его открываем при запуске."""
        items = self._sorted(workdir, lambda entry: entry.updated)
        return items[0] if items else None

    def _timestamp(self) -> str:
        """Строго возрастающая метка времени для порядка активности."""
        now = datetime.now(UTC)
        latest = max((entry.updated for entry in self._entries if entry.updated), default="")
        if latest:
            try:
                last = datetime.fromisoformat(latest)
            except ValueError:
                return now.isoformat()
            if now <= last:
                now = last + timedelta(microseconds=1)
        return now.isoformat()

    def new_session(self, workdir: str, *, title: str = "") -> str:
        now = self._timestamp()
        used = {entry.id for entry in self._entries}
        session_id = uuid4().hex[:8]
        while session_id in used:
            session_id = uuid4().hex[:8]
        self._entries.append(
            SessionEntry(
                id=session_id,
                workdir=workdir,
                title=title[:80],
                created=now,
                updated=now,
            )
        )
        self._save()
        return session_id

    def record(self, session_id: str, workdir: str, *, title: str | None = None) -> None:
        """Отметить активность сессии; заголовок берётся из первого сообщения."""
        now = self._timestamp()
        entry = self.get(session_id)
        if entry is None:
            self._entries.append(
                SessionEntry(
                    id=session_id,
                    workdir=workdir,
                    title=(title or "")[:80],
                    created=now,
                    updated=now,
                )
            )
            self._save()
            return
        entry.workdir = workdir
        if title and not entry.title:
            entry.title = title[:80]
        entry.updated = now
        self._save()

    def set_model(self, session_id: str, workdir: str, model: str | None) -> None:
        """Запомнить выбранную модель сессии, чтобы она пережила перезапуск."""
        now = self._timestamp()
        entry = self.get(session_id)
        if entry is None:
            self._entries.append(
                SessionEntry(
                    id=session_id,
                    workdir=workdir,
                    model=model,
                    created=now,
                    updated=now,
                )
            )
            self._save()
            return
        entry.workdir = workdir
        entry.model = model
        entry.updated = now
        self._save()
