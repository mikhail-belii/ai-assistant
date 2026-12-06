"""OTel-метрики токенов, задач, ошибок и подтверждений."""

from __future__ import annotations

from typing import TYPE_CHECKING

from opentelemetry import metrics as otel_metrics
from opentelemetry.util.types import AttributeValue

from assistant.observability.context import current_context
from assistant.observability.provider import get_meter_provider
from assistant.observability.usage import UsageEvent, get_usage_store

if TYPE_CHECKING:
    from assistant.core.contracts import AgentEvent, Usage

_METER_NAME = "assistant"
_METER_VERSION = "0.1.0"


def _meter() -> otel_metrics.Meter:
    provider = get_meter_provider()
    if provider is not None:
        return provider.get_meter(_METER_NAME, _METER_VERSION)
    return otel_metrics.get_meter(_METER_NAME, _METER_VERSION)


def _counter(name: str, description: str, unit: str = "1") -> otel_metrics.Counter:
    return _meter().create_counter(name, unit=unit, description=description)


def record_task_queued(source: str, interface: str) -> None:
    _counter("assistant.tasks.queued", "Задачи, поставленные в очередь").add(
        1, {"assistant.task.source": source, "assistant.interface": interface}
    )


def record_task_finished(stop_reason: str, source: str) -> None:
    _counter("assistant.tasks", "Завершённые задачи").add(
        1, {"stop_reason": stop_reason, "assistant.task.source": source}
    )


def record_tokens(usage: Usage, *, model: str, provider: str, purpose: str) -> None:
    counter = _counter("assistant.llm.tokens", "Потреблённые токены по типам")
    labels: dict[str, AttributeValue] = {
        "llm.model_name": model,
        "llm.provider": provider,
        "assistant.call_purpose": purpose,
    }
    counter.add(usage.input_tokens, {**labels, "token_type": "input"})
    counter.add(usage.output_tokens, {**labels, "token_type": "output"})
    counter.add(usage.cached_tokens, {**labels, "token_type": "cached"})
    if usage.cost_usd > 0:
        _counter(
            "assistant.llm.cost",
            "Оценка стоимости вызовов моделей по тарифам шлюза",
            unit="USD",
        ).add(usage.cost_usd, labels)


def record_error(error_type: str) -> None:
    _counter("assistant.errors", "Ошибки компонентов").add(1, {"error.type": error_type})


def record_approval(*, approved: bool, decided_by: str) -> None:
    _counter("assistant.approvals", "Решения по подтверждениям").add(
        1,
        {
            "approved": approved,
            "assistant.approval.decided_by": decided_by,
        },
    )


def record_tool_call(name: str, *, is_error: bool) -> None:
    """Считает завершённый вызов инструмента с его результатом."""
    status = "error" if is_error else "success"
    _counter("assistant.tools.calls", "Вызовы инструментов агентом").add(
        1, {"assistant.tool.name": name, "assistant.tool.status": status}
    )


def record_usage(
    *,
    task_id: str,
    usage: Usage,
    model: str,
    provider: str,
    purpose: str,
    source: str,
    interface: str,
) -> None:
    """Учитывает токены в OTel и в локальном офлайн-хранилище."""
    record_tokens(usage, model=model, provider=provider, purpose=purpose)
    store = get_usage_store()
    if store is None:
        return
    store.record(
        UsageEvent(
            task_id=task_id,
            model=model,
            provider=provider,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
            source=source,
            interface=interface,
            purpose=purpose,
            cost_usd=usage.cost_usd,
        )
    )


def record_event(event: AgentEvent) -> None:
    """Метрики и учёт токенов, производные от шины событий рантайма."""
    from assistant.core.contracts import (
        ApprovalResolved,
        ContextCompacted,
        LLMResponded,
        RunFailed,
        RunFinished,
        TaskQueued,
        ToolCallFinished,
    )

    context = current_context()
    interface = context.interface or "cli"
    source = context.source or "owner"
    provider = context.provider or "unknown"
    match event:
        case TaskQueued():
            record_task_queued(event.source, interface)
        case LLMResponded():
            record_usage(
                task_id=event.task_id,
                usage=event.usage,
                model=context.model or event.model,
                provider=provider,
                purpose="agent",
                source=source,
                interface=interface,
            )
        case ContextCompacted():
            if event.method == "summary":
                record_usage(
                    task_id=event.task_id,
                    usage=event.usage,
                    model=event.model or context.model or "summary",
                    provider=provider,
                    purpose="summary",
                    source=source,
                    interface=interface,
                )
        case ToolCallFinished():
            # Результат известен только после завершения вызова.
            record_tool_call(event.call.name, is_error=event.result.is_error)
        case ApprovalResolved():
            record_approval(approved=event.approved, decided_by=event.decided_by)
        case RunFinished():
            record_task_finished(event.stop_reason, source)
        case RunFailed():
            record_task_finished("failed", source)
            record_error("RunFailed")
        case _:
            pass
