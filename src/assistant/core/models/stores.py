from __future__ import annotations

import sqlite3
import tomllib
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from assistant.core.models.profiles import ModelProfile
from assistant.core.models.secrets import SecretBox


class ProfileConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelsFile:
    profiles: list[ModelProfile]
    default: str | None


def load_models_file(path: Path) -> ModelsFile:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ProfileConfigError(f"{path.name}: ошибка синтаксиса TOML: {e}") from e

    raw_models = data.get("models", {})
    if not isinstance(raw_models, dict):
        raise ProfileConfigError(f"{path.name}: раздел [models] должен быть таблицей")

    profiles: list[ModelProfile] = []
    for name, raw in cast(dict[str, Any], raw_models).items():
        if not isinstance(raw, dict):
            raise ProfileConfigError(f"{path.name}: [models.{name}] должен быть таблицей")
        try:
            profiles.append(
                ModelProfile.model_validate({**cast(dict[str, Any], raw), "name": name})
            )
        except ValidationError as e:
            raise ProfileConfigError(f"{path.name}: профиль '{name}': {e}") from e

    default = data.get("default")
    if default is not None and not isinstance(default, str):
        raise ProfileConfigError(f"{path.name}: default должен быть строкой")
    return ModelsFile(profiles=profiles, default=default)


@dataclass(frozen=True)
class StoredProfile:
    profile: ModelProfile
    api_key: str | None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_profiles (
    name TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    api_key_encrypted TEXT
);
CREATE TABLE IF NOT EXISTS registry_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class MissingSecretKeyError(ValueError):
    pass


class SqliteProfileStore:
    def __init__(self, path: Path, secrets: SecretBox | None) -> None:
        self._path = path
        self._secrets = secrets
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(_SCHEMA)

    @property
    def can_store_keys(self) -> bool:
        return self._secrets is not None

    def list(self) -> list[StoredProfile]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload, api_key_encrypted FROM model_profiles ORDER BY name"
            ).fetchall()
        return [self._row_to_profile(str(row[0]), row[1]) for row in rows]

    def get(self, name: str) -> StoredProfile | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload, api_key_encrypted FROM model_profiles WHERE name = ?", (name,)
            ).fetchone()
        return None if row is None else self._row_to_profile(str(row[0]), row[1])

    def save(self, profile: ModelProfile, api_key: str | None) -> None:
        encrypted: str | None = None
        if api_key:
            if self._secrets is None:
                raise MissingSecretKeyError(
                    "Чтобы сохранять ключи провайдеров, задайте ASSISTANT_SECRET_KEY в .env"
                )
            encrypted = self._secrets.encrypt(api_key)
        with self._connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO model_profiles (name, payload, api_key_encrypted) "
                "VALUES (?, ?, ?)",
                (profile.name, profile.model_dump_json(), encrypted),
            )

    def delete(self, name: str) -> bool:
        with self._connection() as conn:
            cursor = conn.execute("DELETE FROM model_profiles WHERE name = ?", (name,))
            return cursor.rowcount > 0

    def get_setting(self, key: str) -> str | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM registry_settings WHERE key = ?", (key,)
            ).fetchone()
        return None if row is None else str(row[0])

    def set_setting(self, key: str, value: str | None) -> None:
        with self._connection() as conn:
            if value is None:
                conn.execute("DELETE FROM registry_settings WHERE key = ?", (key,))
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO registry_settings (key, value) VALUES (?, ?)",
                    (key, value),
                )

    def _row_to_profile(self, payload: str, encrypted: object) -> StoredProfile:
        profile = ModelProfile.model_validate_json(payload)
        api_key: str | None = None
        if isinstance(encrypted, str) and encrypted:
            if self._secrets is None:
                raise MissingSecretKeyError(
                    f"Профиль '{profile.name}' хранит зашифрованный ключ, "
                    "но ASSISTANT_SECRET_KEY не задан"
                )
            api_key = self._secrets.decrypt(encrypted)
        return StoredProfile(profile=profile, api_key=api_key)

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()
