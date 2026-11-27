"""Отказоустойчивый экспорт и адаптивный sampling трейсов."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode

if TYPE_CHECKING:
    from opentelemetry.util.types import Attributes

logger = logging.getLogger(__name__)


class ResilientSpanExporter(SpanExporter):
    """Не роняет приложение, если OTLP-приёмник недоступен.

    Повторные предупреждения выводятся с экспоненциальной задержкой, чтобы не
    засыпать логи при длительном outage.
    """

    def __init__(self, inner: SpanExporter, *, initial_delay_s: float = 1.0) -> None:
        self._inner = inner
        self._delay = initial_delay_s
        self._next_warning = 0.0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            result = self._inner.export(spans)
        except Exception as e:
            self._warn(type(e).__name__)
            return SpanExportResult.FAILURE
        if result == SpanExportResult.SUCCESS:
            self._delay = 1.0
        return result

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        try:
            return bool(self._inner.force_flush(timeout_millis))
        except Exception as e:
            self._warn(type(e).__name__)
            return False

    def shutdown(self) -> None:
        try:
            self._inner.shutdown()
        except Exception as e:
            self._warn(type(e).__name__)

    def _warn(self, error_type: str) -> None:
        now = time.monotonic()
        if now < self._next_warning:
            return
        logger.warning(
            "Экспорт телеметрии недоступен (%s); ассистент продолжает работу", error_type
        )
        self._next_warning = now + self._delay
        self._delay = min(self._delay * 2, 60.0)


class AdaptiveSamplingProcessor(SpanProcessor):
    """Сохраняет весь trace целиком, если задача owner или завершилась ошибкой.

    Событийный sampling на старте спана не знает исход задачи, поэтому все
    спаны сначала записываются в буфер. Решение принимается по корневому
    спану ``assistant.task`` до его закрытия; остальные trace’ы фильтруются
    детерминированно по ``trace_id``.
    """

    def __init__(
        self,
        exporter: SpanExporter,
        *,
        sample_rate: float,
        always_trace_owner: bool = True,
        max_traces: int = 512,
    ) -> None:
        self._exporter = exporter
        self._sample_rate = min(max(sample_rate, 0.0), 1.0)
        self._always_trace_owner = always_trace_owner
        self._max_traces = max(max_traces, 1)
        self._buffers: dict[int, list[ReadableSpan]] = {}
        self._order: deque[int] = deque()
        self._closed = False

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        del span, parent_context

    def on_end(self, span: ReadableSpan) -> None:
        if self._closed:
            return
        span_context = span.get_span_context()
        if span_context is None:
            return
        trace_id = span_context.trace_id
        if trace_id not in self._buffers:
            self._buffers[trace_id] = []
            self._order.append(trace_id)
        self._buffers[trace_id].append(span)

        if not self._is_root(span):
            self._evict_if_needed()
            return

        self._order.remove(trace_id)
        spans = self._buffers.pop(trace_id, [])
        if self._keep(spans):
            self._export(spans)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        del timeout_millis
        return True

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        for trace_id in list(self._order):
            spans = self._buffers.pop(trace_id, [])
            if self._keep(spans):
                self._export(spans)
        self._order.clear()
        self._exporter.shutdown()

    @staticmethod
    def _is_root(span: ReadableSpan) -> bool:
        attributes: Attributes = span.attributes or {}
        return span.name == "assistant.task" and bool(attributes.get("assistant.task.id"))

    def _keep(self, spans: list[ReadableSpan]) -> bool:
        if not spans:
            return False
        span_context = spans[0].get_span_context()
        if span_context is None:
            return False
        trace_id = span_context.trace_id
        root = next((span for span in spans if self._is_root(span)), None)
        if root is not None:
            attributes: Attributes = root.attributes or {}
            if self._always_trace_owner and attributes.get("assistant.task.source") == "owner":
                return True
            if root.status.status_code == StatusCode.ERROR:
                return True
        return self._by_trace_id(trace_id)

    def _by_trace_id(self, trace_id: int) -> bool:
        if self._sample_rate >= 1.0:
            return True
        if self._sample_rate <= 0.0:
            return False
        bucket = int.from_bytes(trace_id.to_bytes(16, "big")[:8], "big") / 2**64
        return bucket < self._sample_rate

    def _evict_if_needed(self) -> None:
        while len(self._buffers) > self._max_traces and self._order:
            trace_id = self._order.popleft()
            self._buffers.pop(trace_id, None)

    def _export(self, spans: list[ReadableSpan]) -> None:
        try:
            self._exporter.export(spans)
        except Exception as e:
            logger.warning("Не удалось экспортировать trace: %s", type(e).__name__)
