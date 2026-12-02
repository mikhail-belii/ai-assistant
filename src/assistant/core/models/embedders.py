from __future__ import annotations

import logging
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ValidationError, field_validator

logger = logging.getLogger(__name__)

ProviderKind = Literal["openai_compatible"]
ProfileSource = Literal["file", "user"]

_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,39}$")


class EmbedderProfile(BaseModel):
    name: str
    provider: ProviderKind = "openai_compatible"
    # Пустое значение — адрес берётся из ASSISTANT_GATEWAY_BASE_URL.
    base_url: str = ""
    model: str
    api_key: str | None = None
    api_key_env: str | None = None
    query_prefix: str = ""
    document_prefix: str = ""
    description: str = ""

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _NAME_PATTERN.match(value):
            raise ValueError(
                "имя профиля: строчные латинские буквы, цифры, '-', '_', '.', до 40 символов"
            )
        return value

    @field_validator("base_url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value:
            return ""
        if not value.startswith(("http://", "https://")):
            raise ValueError("адрес должен начинаться с http:// или https://")
        return value


@dataclass(frozen=True)
class EmbeddersFile:
    profiles: list[EmbedderProfile]
    default: str | None


def load_embedders_file(path: Path) -> EmbeddersFile:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return EmbeddersFile(profiles=[], default=None)
    except tomllib.TOMLDecodeError as e:
        logger.warning("%s: ошибка синтаксиса TOML: %s", path.name, e)
        return EmbeddersFile(profiles=[], default=None)

    raw_models = data.get("embedders", {})
    if not isinstance(raw_models, dict):
        logger.warning("%s: раздел [embedders] должен быть таблицей", path.name)
        return EmbeddersFile(profiles=[], default=None)

    profiles: list[EmbedderProfile] = []
    for name, raw in cast(dict[str, Any], raw_models).items():
        if not isinstance(raw, dict):
            logger.warning("%s: [embedders.%s] должен быть таблицей", path.name, name)
            continue
        try:
            profiles.append(
                EmbedderProfile.model_validate({**cast(dict[str, Any], raw), "name": name})
            )
        except ValidationError as e:
            logger.warning("%s: профиль '%s': %s", path.name, name, e)

    default = data.get("default")
    if default is not None and not isinstance(default, str):
        logger.warning("%s: default должен быть строкой", path.name)
        default = None

    return EmbeddersFile(profiles=profiles, default=default)
