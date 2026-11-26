from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from assistant.observability import Observability, ObservabilityConfig, get_config, set_config
from assistant.observability.usage import get_usage_store, set_usage_store


@pytest.fixture(scope="module")
def span_exporter() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    yield exporter
    exporter.clear()


@pytest.fixture(scope="module")
def observability(span_exporter: InMemorySpanExporter) -> Iterator[Observability]:
    # grpc + подставной exporter: тесты не открывают сетевых соединений и не
    # создают метрический exporter, который мог бы попытаться отправить данные.
    config = ObservabilityConfig(
        enabled=True,
        protocol="grpc",
        endpoint="http://localhost:6006",
        sample_rate=1.0,
    )
    instance = Observability(config, span_exporter=span_exporter, set_global=True)
    yield instance
    instance.shutdown()
    set_config(ObservabilityConfig())


@pytest.fixture(autouse=True)
def reset_observability_state() -> Iterator[None]:
    original_config = get_config()
    original_store = get_usage_store()
    yield
    set_config(original_config)
    set_usage_store(original_store)
