"""Структурированные логи с correlation id задачи и OTel-спана."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

from assistant.observability.context import current_context, trace_ids
from assistant.observability.redaction import redact_text

if TYPE_CHECKING:
    from assistant.config import Settings

_MAX_LOG_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 3


class ContextFilter(logging.Filter):
    """Добавляет поля контекста задачи к каждой записи лога."""

    def filter(self, record: logging.LogRecord) -> bool:
        context = current_context()
        if context.private:
            return False
        trace_id, span_id = trace_ids()
        record.task_id = context.task_id or ""
        record.session_id = context.session_id or ""
        record.source = context.source or ""
        record.interface = context.interface or ""
        record.model = context.model or ""
        record.model_profile = context.model_profile or ""
        record.provider = context.provider or ""
        record.step = context.step
        record.trace_id = trace_id or ""
        record.span_id = span_id or ""
        if not hasattr(record, "error_type"):
            record.error_type = ""
        return True


class JsonLogFormatter(logging.Formatter):
    """Превращает LogRecord в одну строку JSON с фиксированными полями."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
            "task_id": getattr(record, "task_id", ""),
            "session_id": getattr(record, "session_id", ""),
            "source": getattr(record, "source", ""),
            "interface": getattr(record, "interface", ""),
            "model": getattr(record, "model", ""),
            "model_profile": getattr(record, "model_profile", ""),
            "provider": getattr(record, "provider", ""),
            "step": getattr(record, "step", None),
            "trace_id": getattr(record, "trace_id", ""),
            "span_id": getattr(record, "span_id", ""),
            "error_type": getattr(record, "error_type", ""),
            "event": getattr(record, "event", ""),
        }
        security = getattr(record, "security", None)
        if security:
            payload["security"] = security
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class TextLogFormatter(logging.Formatter):
    """Человекочитаемый формат для локальной разработки."""

    def format(self, record: logging.LogRecord) -> str:
        parts: list[str] = [
            self.formatTime(record, "%Y-%m-%d %H:%M:%S"),
            record.levelname,
            record.name,
        ]
        task_id = getattr(record, "task_id", "")
        if task_id:
            parts.append(f"task={task_id}")
        trace_id = getattr(record, "trace_id", "")
        if trace_id:
            parts.append(f"trace={trace_id[:12]}")
        event = getattr(record, "event", "")
        if event:
            parts.append(f"event={event}")
        message = redact_text(record.getMessage())
        prefix = " ".join(parts)
        line = f"{prefix}: {message}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def _resolve_level(value: str | int) -> int:
    if isinstance(value, int):
        return value
    return logging.getLevelNamesMapping().get(value.upper(), logging.WARNING)


def _make_formatter(log_format: str) -> logging.Formatter:
    if log_format.lower() == "json":
        return JsonLogFormatter()
    return TextLogFormatter()


def configure_logging(settings: Settings) -> None:
    """Заменяет basicConfig в CLI: уровни, формат, файл и контекстный фильтр."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    log_file: Path | None = settings.log_file
    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(
                RotatingFileHandler(
                    log_file,
                    maxBytes=_MAX_LOG_BYTES,
                    backupCount=_BACKUP_COUNT,
                    encoding="utf-8",
                )
            )
        except OSError:
            logging.getLogger(__name__).warning(
                "Не удалось открыть лог-файл %s, логи останутся в stderr", log_file
            )

    formatter = _make_formatter(settings.log_format)
    context_filter = ContextFilter()
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.addFilter(context_filter)

    logging.basicConfig(level=_resolve_level(settings.log_level), handlers=handlers, force=True)
    logging.getLogger("opentelemetry.exporter.otlp").setLevel(logging.WARNING)
