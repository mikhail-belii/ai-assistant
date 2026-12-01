"""Безопасная запись значений в пользовательский ``.env``.

Настройки, которые пользователь меняет командами в чате, сохраняются в тот же
``.env``, откуда приложение их читает. Запись атомарная (через временный файл),
существующие строки обновляются на месте, остальные не трогаются.
"""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from dotenv import set_key

PREFIX = "ASSISTANT_"


class ConfigWriteError(ValueError):
    pass


def write_env_values(env_path: Path, values: dict[str, str]) -> None:
    """Записать ``values`` (имена полей Settings) в ``env_path`` как ``ASSISTANT_*``."""
    if env_path.is_symlink():
        raise ConfigWriteError("Для записи настроек нужен обычный файл .env.")
    env_keys = {f"{PREFIX}{name.upper()}": value for name, value in values.items()}
    for key, value in env_keys.items():
        current = os.environ.get(key)
        if current is not None and current != value:
            raise ConfigWriteError(
                f"{key} задан в окружении запуска и переопределит .env. "
                "Измените переменную окружения или перезапустите без неё."
            )
    env_path.parent.mkdir(parents=True, exist_ok=True)
    original = env_path.read_bytes() if env_path.exists() else b""
    temporary = NamedTemporaryFile(dir=env_path.parent, prefix=".env.config.", delete=False)
    staged = Path(temporary.name)
    try:
        with temporary:
            temporary.write(original)
        for key, value in env_keys.items():
            set_key(staged, key, value, encoding="utf-8")
        staged.replace(env_path)
    finally:
        staged.unlink(missing_ok=True)
