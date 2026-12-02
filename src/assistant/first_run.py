"""Подготовка каталога пользователя при первом запуске.

Чтобы установленный ассистент работал «из коробки», при первом запуске мы копируем
в каталог пользователя (``ASSISTANT_CONFIG_DIR``) стандартные ``models.toml``,
``embeddings.toml``, ``skills/`` и создаём ``.env`` со сгенерированным
мастер-ключом. Операция идемпотентна: существующие файлы не перезаписываются.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from assistant.core.models.secrets import generate_secret_key

_DEFAULTS = Path(__file__).resolve().parent / "defaults"

_ENV_TEMPLATE = """\
# Создано автоматически при первом запуске ассистента.
ASSISTANT_SECRET_KEY={key}

# Укажите ключ облачного провайдера и модель по умолчанию, например:
# DEEPSEEK_API_KEY=
# ASSISTANT_DEFAULT_MODEL=deepseek
"""


def ensure_user_config(config_dir: Path) -> None:
    """Заполнить ``config_dir`` стандартной конфигурацией, не трогая существующие файлы."""
    config_dir.mkdir(parents=True, exist_ok=True)
    _copy_missing(_DEFAULTS / "models.toml", config_dir / "models.toml")
    _copy_missing(_DEFAULTS / "embeddings.toml", config_dir / "embeddings.toml")
    _copy_tree(_DEFAULTS / "skills", config_dir / "skills")
    _ensure_env(config_dir / ".env")


def _copy_missing(source: Path, target: Path) -> None:
    if source.is_file() and not target.exists():
        shutil.copy2(source, target)


def _copy_tree(source: Path, target: Path) -> None:
    if not source.is_dir():
        return
    for item in source.rglob("*"):
        if not item.is_file():
            continue
        relative = item.relative_to(source)
        destination = target / relative
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)


def _ensure_env(env_path: Path) -> None:
    if env_path.exists():
        return
    env_path.write_text(_ENV_TEMPLATE.format(key=generate_secret_key()), encoding="utf-8")
