from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from assistant.core.contracts import ToolError

GITHUB_REPOSITORIES_DB = "github_repositories.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS repositories (
    name TEXT PRIMARY KEY COLLATE NOCASE NOT NULL
)
"""


class GitHubRepositoryStore:
    """Local GitHub repository grants shared by the console and Telegram."""

    def __init__(self, path: Path) -> None:
        self._path = path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with self._connection() as conn:
                conn.execute(_SCHEMA)
        except (OSError, sqlite3.Error):
            raise ToolError("Не удалось открыть список разрешённых репозиториев GitHub.") from None

    def repositories(self) -> tuple[str, ...]:
        try:
            with self._connection() as conn:
                rows = conn.execute("SELECT name FROM repositories ORDER BY name").fetchall()
        except sqlite3.Error:
            raise ToolError(
                "Не удалось прочитать список разрешённых репозиториев GitHub."
            ) from None
        return tuple(str(row[0]) for row in rows)

    def add(self, repository: str) -> str:
        try:
            with self._connection() as conn:
                conn.execute("INSERT OR IGNORE INTO repositories (name) VALUES (?)", (repository,))
                row = conn.execute(
                    "SELECT name FROM repositories WHERE name = ?", (repository,)
                ).fetchone()
                if row is not None:
                    return str(row[0])
        except sqlite3.Error:
            raise ToolError("Не удалось сохранить разрешение на репозиторий GitHub.") from None
        raise ToolError("Не удалось подтвердить сохранение разрешения на репозиторий GitHub.")

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path, timeout=1)
        try:
            with conn:
                yield conn
        finally:
            conn.close()
