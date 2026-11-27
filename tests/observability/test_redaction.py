import json
from pathlib import Path
from typing import cast

from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

from assistant.core.contracts import (
    RunStarted,
    ToolCall,
    ToolCallFinished,
    ToolResult,
)
from assistant.harness import JsonlTracer
from assistant.observability import ObservabilityConfig, redact_event, redact_text, set_config

_TRACE_ID = 0xABCDEF1234567890ABCDEF1234567890
_SPAN_ID = 0xABCDEF1234567890


def test_mask_secrets_covers_keys_and_bearer_tokens() -> None:
    line = (
        "OPENAI_API_KEY=sk-abcdefgh1234 bearer Bearer token123456 api_key=xyz123456 "
        "password=hunter2"
    )
    masked = redact_text(line)
    for secret in ("sk-abcdefgh1234", "token123456", "xyz123456", "hunter2"):
        assert secret not in masked
    assert masked.count("[REDACTED]") >= 4


def test_env_style_secrets_and_authorization_header_are_masked() -> None:
    line = (
        "DEEPSEEK_API_KEY=sk-abcdefgh123456789 "
        "Authorization: Bearer token1234567890 "
        "SECRET_KEY=hunter2 PRIVATE_KEY=private123456"
    )
    masked = redact_text(line)
    for secret in (
        "sk-abcdefgh123456789",
        "token1234567890",
        "hunter2",
        "private123456",
    ):
        assert secret not in masked
    assert masked.count("[REDACTED]") == 4


def test_run_command_arguments_and_output_are_blanked_by_default() -> None:
    set_config(ObservabilityConfig())
    record = redact_event(
        ToolCallFinished(
            task_id="task-1",
            step=1,
            call=ToolCall(
                id="call-1",
                name="run_command",
                arguments={"command": "echo DEEPSEEK_API_KEY=sk-abcdefgh1234"},
            ),
            result=ToolResult.ok("输出 с секретом sk-zzzzzzzzzzzz"),
            duration_ms=5,
        )
    )
    call = record["call"]
    result = record["result"]
    assert isinstance(call, dict) and isinstance(result, dict)
    assert call["arguments"] == {}
    assert result["content"] == ""
    assert "sk-abcdefgh1234" not in str(record)
    assert "sk-zzzzzzzzzzzz" not in str(record)


def test_redact_event_keeps_metadata_and_drops_content_by_default() -> None:
    set_config(ObservabilityConfig())
    record = redact_event(
        RunStarted(
            task_id="task-1",
            text="очень длинный промпт " * 20,
            system_prompt="секретная инструкция",
            model="fake",
        )
    )

    assert record["task_id"] == "task-1"
    assert record["type"] == "run_started"
    assert record["model"] == "fake"
    assert record["text"] == ""
    assert record["system_prompt"] == ""


def test_memory_context_is_blanked_by_default() -> None:
    set_config(ObservabilityConfig())
    record = redact_event(
        RunStarted(
            task_id="task-1",
            text="x",
            system_prompt="инструкция",
            memory_context="приватное воспоминание",
        )
    )

    assert record["memory_context"] == ""
    assert "приватное воспоминание" not in str(record)


def test_capture_content_is_limited_and_still_masks_secrets() -> None:
    set_config(ObservabilityConfig(capture_content=True, capture_chars=12))
    record = redact_event(RunStarted(task_id="task-1", text="x" * 40))
    assert record["text"] == "x" * 12

    set_config(ObservabilityConfig(capture_content=True, capture_chars=2000))
    record = redact_event(RunStarted(task_id="task-1", text="ключ sk-abcdefgh123456789"))
    text = str(record["text"])
    assert "sk-abcdefgh123456789" not in text
    assert "[REDACTED]" in text


async def test_jsonl_writes_metadata_and_trace_ids_without_content(tmp_path: Path) -> None:
    set_config(ObservabilityConfig())
    tracer = JsonlTracer(tmp_path / "traces")
    span_context = SpanContext(
        trace_id=_TRACE_ID,
        span_id=_SPAN_ID,
        is_remote=False,
        trace_flags=TraceFlags(1),
    )

    with trace.use_span(NonRecordingSpan(span_context), end_on_exit=False):
        await tracer.handle(
            RunStarted(
                task_id="task-1",
                text="sk-abcdefgh1234 приватный текст",
                system_prompt="приватная инструкция",
            )
        )

    raw = tracer.path_for("task-1").read_text(encoding="utf-8")
    assert "sk-abcdefgh1234" not in raw
    assert "приватный текст" not in raw
    assert "приватная инструкция" not in raw
    record = cast(dict[str, object], json.loads(raw.strip()))
    assert record["trace_id"] == f"{_TRACE_ID:032x}"
    assert record["span_id"] == f"{_SPAN_ID:016x}"
    assert record["text"] == ""
