"""Конфигурация наблюдаемости и политика captures контента."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from assistant.config import Settings

TraceProtocol = Literal["http/protobuf", "grpc"]


@dataclass(frozen=True, slots=True)
class ObservabilityConfig:
    enabled: bool = False
    endpoint: str = "http://localhost:6006"
    protocol: TraceProtocol = "http/protobuf"
    sample_rate: float = 1.0
    project_name: str = "ai-assistant"
    capture_content: bool = False
    capture_chars: int = 2000
    always_trace_owner: bool = True
    service_version: str = "0.1.0"

    @classmethod
    def from_settings(cls, settings: Settings) -> ObservabilityConfig:
        endpoint = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT") or settings.trace_endpoint
        return cls(
            enabled=settings.tracing_enabled,
            endpoint=endpoint,
            protocol=settings.trace_protocol,
            sample_rate=settings.tracing_sample_rate,
            project_name=settings.phoenix_project_name,
            capture_content=settings.trace_capture_content,
            capture_chars=settings.trace_capture_chars,
            always_trace_owner=settings.always_trace_owner,
            service_version=_service_version(),
        )


def _service_version() -> str:
    try:
        from importlib.metadata import version

        return version("assistant")
    except Exception:
        return "0.1.0"


_config = ObservabilityConfig()


def get_config() -> ObservabilityConfig:
    return _config


def set_config(config: ObservabilityConfig) -> None:
    global _config
    _config = config
