"""Мост между AgentEvent и OTel span events / метриками."""

from __future__ import annotations

import logging

from opentelemetry import trace
from opentelemetry.util.types import AttributeValue

from assistant.core.contracts import (
    AgentEvent,
    ApprovalResolved,
    ContextCompacted,
    InjectionDetected,
    LLMResponded,
    RunFailed,
    RunFinished,
    RunStarted,
    TaskQueued,
    ToolCallFinished,
    ToolCallStarted,
)
from assistant.observability import metrics
from assistant.observability.redaction import mask_secrets

logger = logging.getLogger(__name__)


def _event_attributes(event: AgentEvent) -> dict[str, AttributeValue]:
    attrs: dict[str, AttributeValue] = {
        "assistant.task.id": event.task_id,
        "assistant.event.type": event.type,
    }
    match event:
        case TaskQueued():
            attrs["assistant.task.source"] = event.source
            attrs["assistant.queue.position"] = event.position
        case RunStarted():
            attrs["gen_ai.request.model"] = event.model
        case LLMResponded():
            attrs["gen_ai.request.model"] = event.model
            attrs["assistant.llm.duration_ms"] = event.duration_ms
            attrs["assistant.run.usage.input_tokens"] = event.usage.input_tokens
            attrs["assistant.run.usage.output_tokens"] = event.usage.output_tokens
        case ContextCompacted():
            if event.model:
                attrs["gen_ai.request.model"] = event.model
            attrs["assistant.context.method"] = event.method or "unknown"
            attrs["assistant.context.tokens_before"] = event.tokens_before
            attrs["assistant.context.tokens_after"] = event.tokens_after
            attrs["assistant.context.dropped_messages"] = event.dropped_messages
        case ToolCallStarted():
            attrs["assistant.tool.name"] = event.call.name
        case ApprovalResolved():
            attrs["assistant.approval.approved"] = event.approved
            attrs["assistant.approval.decided_by"] = event.decided_by
            attrs["assistant.tool.name"] = event.call.name
        case ToolCallFinished():
            attrs["assistant.tool.name"] = event.call.name
            attrs["assistant.tool.duration_ms"] = event.duration_ms
            attrs["assistant.tool.is_error"] = event.result.is_error
            attrs["assistant.tool.status"] = "error" if event.result.is_error else "success"
        case InjectionDetected():
            attrs["assistant.security.origin"] = event.origin
            attrs["assistant.security.severity"] = event.severity
            attrs["assistant.security.reasons"] = ", ".join(event.reasons)
            if event.tool:
                attrs["assistant.security.tool"] = event.tool
        case RunFinished():
            attrs["assistant.run.stop_reason"] = event.stop_reason
            attrs["assistant.run.steps"] = event.steps
            attrs["assistant.run.usage.input_tokens"] = event.usage.input_tokens
            attrs["assistant.run.usage.output_tokens"] = event.usage.output_tokens
            attrs["assistant.run.usage.cached_tokens"] = event.usage.cached_tokens
        case RunFailed():
            attrs["assistant.run.steps"] = event.steps
            attrs["error.type"] = "RunFailed"
            attrs["assistant.run.error"] = mask_secrets(event.error)[:200]
        case _:
            pass
    return attrs


class OtelEventSink:
    """Добавляет события шины в активный спан и считает метрики."""

    async def handle(self, event: AgentEvent) -> None:
        span = trace.get_current_span()
        if span.is_recording():
            try:
                span.add_event(f"assistant.{event.type}", attributes=_event_attributes(event))
            except Exception:
                # Наблюдаемость не должна ломать выполнение задачи.
                logger.exception("Не удалось записать событие %s в спан", event.type)
        metrics.record_event(event)
