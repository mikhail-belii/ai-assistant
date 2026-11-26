from collections.abc import Sequence

import pytest
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import Status, StatusCode

from assistant.observability.sampling import AdaptiveSamplingProcessor, ResilientSpanExporter


class _BrokenExporter(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        del spans
        raise RuntimeError("OTLP недоступен")

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        del timeout_millis
        raise RuntimeError("OTLP недоступен")

    def shutdown(self) -> None:
        raise RuntimeError("OTLP недоступен")


def _provider(exporter: SpanExporter, rate: float, always_owner: bool) -> TracerProvider:
    provider = TracerProvider(
        resource=Resource.create({SERVICE_NAME: "test"}), sampler=ALWAYS_ON
    )
    provider.add_span_processor(
        AdaptiveSamplingProcessor(
            exporter, sample_rate=rate, always_trace_owner=always_owner
        )
    )
    return provider


def _make_trace(
    provider: TracerProvider, task_id: str, source: str, *, failed: bool = False
) -> None:
    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span(
        "assistant.task",
        attributes={"assistant.task.id": task_id, "assistant.task.source": source},
    ) as root:
        if failed:
            root.set_status(Status(StatusCode.ERROR, "RunFailed"))
        with tracer.start_as_current_span("llm.generate"):
            pass


def test_resilient_exporter_swallows_failures_and_throttles_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exporter = ResilientSpanExporter(_BrokenExporter(), initial_delay_s=60.0)

    assert exporter.export(()) == SpanExportResult.FAILURE
    assert exporter.export(()) == SpanExportResult.FAILURE
    assert exporter.force_flush() is False
    exporter.shutdown()

    warnings = [line for line in caplog.text.splitlines() if "Экспорт телеметрии" in line]
    assert len(warnings) == 1


def test_owner_and_failed_traces_are_always_kept() -> None:
    owner_exporter = InMemorySpanExporter()
    owner_provider = _provider(owner_exporter, rate=0.0, always_owner=True)
    _make_trace(owner_provider, "owner-1", "owner")
    assert len(owner_exporter.get_finished_spans()) == 2
    owner_provider.shutdown()

    error_exporter = InMemorySpanExporter()
    error_provider = _provider(error_exporter, rate=0.0, always_owner=False)
    _make_trace(error_provider, "auto-1", "autonomous", failed=True)
    assert len(error_exporter.get_finished_spans()) == 2
    error_provider.shutdown()


def test_autonomous_success_is_dropped_at_zero_rate_and_kept_at_full_rate() -> None:
    dropped_exporter = InMemorySpanExporter()
    dropped_provider = _provider(dropped_exporter, rate=0.0, always_owner=False)
    _make_trace(dropped_provider, "auto-2", "autonomous")
    assert dropped_exporter.get_finished_spans() == ()
    dropped_provider.shutdown()

    kept_exporter = InMemorySpanExporter()
    kept_provider = _provider(kept_exporter, rate=1.0, always_owner=False)
    _make_trace(kept_provider, "auto-3", "autonomous")
    assert len(kept_exporter.get_finished_spans()) == 2
    kept_provider.shutdown()
