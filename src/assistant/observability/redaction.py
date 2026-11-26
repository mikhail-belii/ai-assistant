"""Единая политика маскировки секретов и содержимого в логах/трейсах."""

from __future__ import annotations

import json
import re
from typing import cast

from assistant.core.contracts import AGENT_EVENT_ADAPTER, AgentEvent
from assistant.observability.config import get_config

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}", re.IGNORECASE),
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._-]{8,}"),
    re.compile(r"(?i)([A-Z0-9_]*api[_-]?key\s*[=:]\s*\"?)[^\s\"',;]+"),
    re.compile(r"(?i)([A-Z0-9_]*password\s*[=:]\s*\"?)[^\s\"',;]+"),
    re.compile(r"(?i)([A-Z0-9_]*access[_-]?token\s*[=:]\s*\"?)[^\s\"',;]+"),
    re.compile(r"(?i)([A-Z0-9_]*secret[_-]?key\s*[=:]\s*\"?)[^\s\"',;]+"),
    re.compile(r"(?i)([A-Z0-9_]*private[_-]?key\s*[=:]\s*\"?)[^\s\"',;]+"),
)

# Содержимое по умолчанию в трейсы не попадает: только метаданные события.
_BLANK_KEYS = frozenset(
    {
        "text",
        "system_prompt",
        "memory_context",
        "content",
        "reasoning",
        "answer",
        "instruction",
        "task_text",
        "invalid_arguments",
    }
)
_MESSAGE_KEYS = frozenset({"new_messages"})
_ARGUMENT_KEYS = frozenset({"arguments"})


def mask_secrets(text: str) -> str:
    result = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            result = pattern.sub(r"\1[REDACTED]", result)
        else:
            result = pattern.sub("[REDACTED]", result)
    return result


def redact_text(text: str) -> str:
    """Маскирует секреты в строке лога."""
    return mask_secrets(text)


def _truncate(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    return text[:limit]


def _redact_value(value: object, key: str | None = None) -> object:
    config = get_config()
    if key in _ARGUMENT_KEYS and not config.capture_content:
        return {} if isinstance(value, dict) else ""
    if isinstance(value, str):
        masked = mask_secrets(value)
        if key in _BLANK_KEYS and not config.capture_content:
            return ""
        return _truncate(masked, config.capture_chars)
    if isinstance(value, dict):
        mapping = cast(dict[object, object], value)
        return {str(k): _redact_value(v, str(k)) for k, v in mapping.items()}
    if isinstance(value, list):
        sequence = cast(list[object], value)
        if key in _MESSAGE_KEYS and not config.capture_content:
            return []
        return [_redact_value(item, key if key in _BLANK_KEYS else None) for item in sequence]
    if isinstance(value, tuple):
        sequence = cast(tuple[object, ...], value)
        return [_redact_value(item) for item in sequence]
    return value


def redact_event(event: AgentEvent) -> dict[str, object]:
    """Возвращает событие с применённой политикой конфиденциальности."""
    raw: object = cast(object, json.loads(AGENT_EVENT_ADAPTER.dump_json(event)))
    redacted = _redact_value(raw)
    if not isinstance(redacted, dict):
        return {}
    mapping = cast(dict[object, object], redacted)
    return {str(k): v for k, v in mapping.items()}


# Публичный алиас для кода, следующего формулировке плана.
redact = redact_event
