"""Создание и закрытие OTel TracerProvider / MeterProvider."""

from __future__ import annotations

import logging

from opentelemetry import metrics as otel_metrics
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from assistant.observability.config import ObservabilityConfig, set_config
from assistant.observability.sampling import AdaptiveSamplingProcessor, ResilientSpanExporter

logger = logging.getLogger(__name__)

_meter_provider: MeterProvider | None = None


def get_meter_provider() -> MeterProvider | None:
    return _meter_provider


def otlp_endpoint(endpoint: str, signal: str) -> str:
    """Приводит базовый адрес Phoenix к адресу конкретного OTLP-сигнала."""
    base = endpoint.rstrip("/")
    if base.endswith(f"/v1/{signal}"):
        return base
    if base.endswith("/v1"):
        return f"{base}/{signal}"
    return f"{base}/v1/{signal}"


class Observability:
    """Владеет провайдерами телеметрии и гарантирует сброс спанов на выходе."""

    def __init__(
        self,
        config: ObservabilityConfig,
        *,
        span_exporter: SpanExporter | None = None,
        set_global: bool = True,
    ) -> None:
        global _meter_provider
        self.config = config
        self._provider: TracerProvider | None = None
        self._metric_provider: MeterProvider | None = None
        self._closed = False
        set_config(config)

        if not config.enabled:
            _meter_provider = None
            logger.info("Трассировка отключена (ASSISTANT_TRACING_ENABLED=false)")
            return

        resource = Resource.create(
            {
                SERVICE_NAME: "ai-assistant",
                SERVICE_VERSION: config.service_version,
                "assistant.project": config.project_name,
                # Имя проекта, которое Phoenix читает из resource attributes.
                "openinference.project.name": config.project_name,
            }
        )
        exporter = ResilientSpanExporter(span_exporter or self._build_span_exporter(config))
        self._provider = TracerProvider(resource=resource, sampler=ALWAYS_ON)
        if config.sample_rate >= 1.0:
            self._provider.add_span_processor(BatchSpanProcessor(exporter))
        else:
            self._provider.add_span_processor(
                AdaptiveSamplingProcessor(
                    exporter,
                    sample_rate=config.sample_rate,
                    always_trace_owner=config.always_trace_owner,
                )
            )
        if set_global and self._can_set_tracer_provider():
            trace.set_tracer_provider(self._provider)

        if config.protocol == "http/protobuf":
            metric_exporter = OTLPMetricExporter(endpoint=otlp_endpoint(config.endpoint, "metrics"))
            self._metric_provider = MeterProvider(
                resource=resource,
                metric_readers=[PeriodicExportingMetricReader(metric_exporter)],
            )
            if set_global:
                otel_metrics.set_meter_provider(self._metric_provider)
            _meter_provider = self._metric_provider

        logger.info(
            "Трассировка включена: endpoint=%s, protocol=%s, sample_rate=%s",
            config.endpoint,
            config.protocol,
            config.sample_rate,
        )

    @staticmethod
    def _can_set_tracer_provider() -> bool:
        current = trace.get_tracer_provider()
        return isinstance(current, trace.ProxyTracerProvider | trace.NoOpTracerProvider)

    @staticmethod
    def _build_span_exporter(config: ObservabilityConfig) -> SpanExporter:
        if config.protocol == "grpc":
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter as GrpcSpanExporter,
            )

            endpoint = config.endpoint.removeprefix("https://").removeprefix("http://").rstrip("/")
            return GrpcSpanExporter(endpoint=endpoint)
        return OTLPSpanExporter(endpoint=otlp_endpoint(config.endpoint, "traces"))

    @property
    def tracer(self) -> trace.Tracer:
        if self._provider is not None:
            return self._provider.get_tracer("assistant", self.config.service_version)
        return trace.get_tracer("assistant", self.config.service_version)

    def force_flush(self) -> bool:
        if self._provider is None:
            return True
        return self._provider.force_flush()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.force_flush()
        if self._provider is not None:
            self._provider.shutdown()
        if self._metric_provider is not None:
            self._metric_provider.shutdown()
        _meter_provider = None
        logger.info("Телеметрия остановлена")
