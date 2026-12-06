import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, cast

import pytest
from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

from assistant.config import Settings
from assistant.observability import bind_task_context, configure_logging
from assistant.observability.logging import ContextFilter, JsonLogFormatter, TextLogFormatter

_TRACE_ID = 0x1234567890ABCDEF1234567890ABCDEF
_SPAN_ID = 0x1234567890ABCDEF


def _record(message: str) -> logging.LogRecord:
    return logging.LogRecord("assistant.test", logging.INFO, __file__, 1, message, (), None)


def _span() -> NonRecordingSpan:
    context = SpanContext(
        trace_id=_TRACE_ID,
        span_id=_SPAN_ID,
        is_remote=False,
        trace_flags=TraceFlags(1),
    )
    return NonRecordingSpan(context)


def test_json_log_includes_task_and_trace_ids() -> None:
    with (
        bind_task_context(
            task_id="task-1",
            session_id="session-1",
            source="owner",
            interface="telegram",
            model="fake-model",
            model_profile="fake",
        ),
        trace.use_span(_span(), end_on_exit=False),
    ):
        record = _record("запрос с ключом sk-abcdefgh1234")
        assert ContextFilter().filter(record)
        payload = cast(dict[str, object], json.loads(JsonLogFormatter().format(record)))

    assert payload["task_id"] == "task-1"
    assert payload["session_id"] == "session-1"
    assert payload["interface"] == "telegram"
    assert payload["model"] == "fake-model"
    assert payload["model_profile"] == "fake"
    assert payload["trace_id"] == f"{_TRACE_ID:032x}"
    assert payload["span_id"] == f"{_SPAN_ID:016x}"
    assert "sk-abcdefgh1234" not in str(payload["message"])
    assert "[REDACTED]" in str(payload["message"])


def test_log_without_task_context_is_safe() -> None:
    record = _record("обычная строка")
    assert ContextFilter().filter(record)
    payload = cast(dict[str, object], json.loads(JsonLogFormatter().format(record)))

    assert payload["task_id"] == ""
    assert payload["trace_id"] == ""
    assert payload["message"] == "обычная строка"
    assert payload["event"] == ""


def test_json_log_includes_security_event_fields() -> None:
    record = _record("обнаружена попытка prompt injection")
    record_any = cast(Any, record)
    record_any.event = "prompt_injection.detected"
    record_any.security = {
        "origin": "tool_output",
        "tool": "web_read",
        "severity": "high",
        "reasons": ["override", "prompt_leak"],
    }
    assert ContextFilter().filter(record)

    payload = cast(dict[str, object], json.loads(JsonLogFormatter().format(record)))
    details = cast(dict[str, object], payload["security"])

    assert payload["event"] == "prompt_injection.detected"
    assert details["origin"] == "tool_output"
    assert details["tool"] == "web_read"
    assert details["reasons"] == ["override", "prompt_leak"]


def test_text_log_includes_event_name() -> None:
    record = _record("обнаружена попытка prompt injection")
    cast(Any, record).event = "prompt_injection.detected"

    line = TextLogFormatter().format(record)

    assert "event=prompt_injection.detected" in line


def test_configure_logging_installs_json_handlers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured_handlers: list[logging.Handler] = []
    captured_level: int = 0

    def fake_basicConfig(level: int, handlers: list[logging.Handler], force: bool) -> None:
        nonlocal captured_level
        captured_level = level
        captured_handlers.extend(handlers)

    monkeypatch.setattr(logging, "basicConfig", fake_basicConfig)
    settings = Settings.load(
        None,
        log_level="DEBUG",
        log_format="json",
        log_file=tmp_path / "logs" / "assistant.log",
    )

    try:
        configure_logging(settings)
        assert captured_level == logging.DEBUG
        assert any(isinstance(h.formatter, JsonLogFormatter) for h in captured_handlers)
        assert any(isinstance(h, RotatingFileHandler) for h in captured_handlers)
    finally:
        for handler in captured_handlers:
            handler.close()


def test_default_log_level_is_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[int, list[logging.Handler]]] = []

    def fake_basicConfig(level: int, handlers: list[logging.Handler], force: bool) -> None:
        captured.append((level, handlers))

    monkeypatch.setattr(logging, "basicConfig", fake_basicConfig)

    try:
        configure_logging(Settings.load(None))
        assert captured[0][0] == logging.WARNING
    finally:
        for _, handlers in captured:
            for handler in handlers:
                handler.close()
