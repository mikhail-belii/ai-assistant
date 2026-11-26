from __future__ import annotations

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, Sum

from assistant.core.contracts import ToolCall, ToolCallFinished, ToolResult
from assistant.observability import metrics as metrics_module


def _finished(name: str, *, is_error: bool) -> ToolCallFinished:
    result = ToolResult.error("fail") if is_error else ToolResult.ok("ok")
    return ToolCallFinished(
        task_id="task-1",
        step=1,
        call=ToolCall(id="call-1", name=name),
        result=result,
        duration_ms=1,
    )


def test_tool_calls_counter_tracks_name_and_result(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    monkeypatch.setattr(metrics_module, "get_meter_provider", lambda: provider)

    metrics_module.record_event(_finished("run_command", is_error=False))
    metrics_module.record_event(_finished("run_command", is_error=False))
    metrics_module.record_event(_finished("read_file", is_error=True))

    metrics_data = reader.get_metrics_data()
    assert metrics_data is not None

    counts: dict[tuple[str, str], float] = {}
    attribute_keys: list[set[str]] = []
    for resource_metric in metrics_data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                if metric.name != "assistant.tools.calls":
                    continue
                assert isinstance(metric.data, Sum)
                for point in metric.data.data_points:
                    raw_attributes = point.attributes or {}
                    attributes = {str(key): str(value) for key, value in raw_attributes.items()}
                    attribute_keys.append(set(attributes))
                    name = attributes.get("assistant.tool.name")
                    status = attributes.get("assistant.tool.status")
                    assert isinstance(name, str)
                    assert isinstance(status, str)
                    counts[(name, status)] = point.value

    provider.shutdown()

    assert counts == {
        ("run_command", "success"): 2.0,
        ("read_file", "error"): 1.0,
    }
    assert all(
        keys == {"assistant.tool.name", "assistant.tool.status"} for keys in attribute_keys
    )
