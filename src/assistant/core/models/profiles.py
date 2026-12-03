from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from assistant.core.context import ContextLimits

ProviderKind = Literal["openai_compatible"]
ProfileSource = Literal["file", "user"]

_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,39}$")


class ModelProfile(BaseModel):
    name: str
    provider: ProviderKind = "openai_compatible"
    # Пустое значение — адрес берётся из ASSISTANT_GATEWAY_BASE_URL.
    base_url: str = ""
    model: str
    context_window: int = Field(default=8192, ge=1024)
    max_output_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = 0.0
    api_key_env: str | None = None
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

    def context_limits(
        self,
        compact_after_tokens: int | None = None,
        max_tokens: int | None = None,
        keep_recent_steps: int = 2,
    ) -> ContextLimits:
        reserve = self.max_output_tokens or self.context_window // 4
        hard = max(self.context_window - reserve - 512, self.context_window // 2)
        return ContextLimits(
            compact_after_tokens=compact_after_tokens or self.context_window // 2,
            max_tokens=max_tokens or hard,
            keep_recent_steps=keep_recent_steps,
        )


class ProfileInfo(BaseModel):
    profile: ModelProfile
    source: ProfileSource
    has_key: bool
    masked_key: str | None = None
    is_default: bool = False


def mask_key(key: str) -> str:
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:3]}…{key[-4:]}"
