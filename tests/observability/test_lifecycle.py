import asyncio
from collections.abc import Sequence
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from assistant.config import Settings
from assistant.core.agent import Agent
from assistant.core.contracts import GenerationSettings, Task
from assistant.core.runtime import AgentRuntime
from assistant.core.tools import ToolRegistry
from assistant.harness import InMemorySessionStore
from assistant.observability import Observability, ObservabilityConfig
from assistant.testing import FakeLLMClient, reply_text


class _FailingSpanExporter(SpanExporter):
    """Имитирует недоступный OTLP-приёмник без сетевых вызовов."""

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return SpanExportResult.FAILURE

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return False


def test_shutdown_flushes_pending_spans_and_is_idempotent() -> None:
    exporter = InMemorySpanExporter()
    instance = Observability(
        ObservabilityConfig(enabled=True, protocol="grpc", sample_rate=1.0),
        span_exporter=exporter,
        set_global=False,
    )

    with instance.tracer.start_as_current_span("manual.span"):
        pass

    assert instance.force_flush()
    assert [span.name for span in exporter.get_finished_spans()] == ["manual.span"]

    instance.shutdown()
    instance.shutdown()
    assert len(exporter.get_finished_spans()) == 1


def test_telemetry_is_disabled_by_default_without_network() -> None:
    settings = Settings.load(None)
    assert settings.tracing_enabled is False
    assert settings.trace_capture_content is False

    instance = Observability(ObservabilityConfig.from_settings(settings), set_global=False)
    assert instance.force_flush()
    instance.shutdown()


async def test_unavailable_exporter_does_not_fail_task() -> None:
    instance = Observability(
        ObservabilityConfig(enabled=True, protocol="grpc", sample_rate=1.0),
        span_exporter=_FailingSpanExporter(),
        set_global=False,
    )
    agent = Agent(
        llm=FakeLLMClient([reply_text("готово")]),
        tools=ToolRegistry([]),
        settings=GenerationSettings(model="fake"),
        workdir=Path("."),
    )
    runtime = AgentRuntime(agent, InMemorySessionStore(), observability=instance)

    try:
        async with runtime:
            handle = await runtime.submit(Task(text="проверка"))
            result = await asyncio.wait_for(handle.result(), timeout=5)
            await asyncio.wait_for(runtime.wait_idle(), timeout=5)
    finally:
        instance.shutdown()

    assert result.type == "run_finished"
