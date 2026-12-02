"""Сквозной контекст задачи для логов, JSONL-трейсов и OTel-спанов."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from opentelemetry import trace


@dataclass(frozen=True, slots=True)
class TaskContext:
    task_id: str | None = None
    session_id: str | None = None
    source: str | None = None
    interface: str | None = None
    model: str | None = None
    model_profile: str | None = None
    provider: str | None = None
    step: int | None = None
    private: bool = False


_context: ContextVar[TaskContext | None] = ContextVar("assistant_task_context", default=None)
_call_purpose: ContextVar[str] = ContextVar("assistant_call_purpose", default="agent")


def current_call_purpose() -> str:
    """Назначение текущего вызова модели: agent, summary или embedding."""
    return _call_purpose.get()


@contextmanager
def bind_call_purpose(purpose: str) -> Generator[str]:
    """Помечает вложенные LLM-вызовы, чтобы не смешивать их с agent-расходом."""
    token = _call_purpose.set(purpose)
    try:
        yield purpose
    finally:
        _call_purpose.reset(token)


def current_context() -> TaskContext:
    return _context.get() or TaskContext()


@contextmanager
def bind_task_context(
    *,
    task_id: str | None = None,
    session_id: str | None = None,
    source: str | None = None,
    interface: str | None = None,
    model: str | None = None,
    model_profile: str | None = None,
    provider: str | None = None,
    private: bool = False,
) -> Generator[TaskContext]:
    """Привязывает идентификаторы задачи ко всем логам внутри блока."""
    context = TaskContext(
        task_id=task_id,
        session_id=session_id,
        source=source,
        interface=interface,
        model=model,
        model_profile=model_profile,
        provider=provider,
        private=private,
    )
    token = _context.set(context)
    try:
        yield context
    finally:
        _context.reset(token)


def update_task_context(**fields: str | int | None) -> None:
    """Обновляет отдельные поля контекста (модель, шаг) без вложенных менеджеров."""
    allowed = {
        "task_id",
        "session_id",
        "source",
        "interface",
        "model",
        "model_profile",
        "provider",
        "step",
    }
    updates = {name: value for name, value in fields.items() if name in allowed}
    _context.set(replace(current_context(), **updates))


def set_interface(interface: str) -> None:
    """Устанавливает канал интерфейса для логов вне обработки задачи."""
    update_task_context(interface=interface)


def gateway_metadata() -> dict[str, str]:
    """Метаданные задачи для запросов к LLM-шлюзу.

    LiteLLM пишет их в логи и спаны, поэтому вызов можно связать с задачей,
    сессией и каналом, не добавляя поля в контракт ``LLMClient``.
    """
    context = current_context()
    values: dict[str, str | int | None] = {
        "task_id": context.task_id,
        "session_id": context.session_id,
        "source": context.source,
        "interface": context.interface,
        "model_profile": context.model_profile,
        "call_purpose": current_call_purpose(),
        "step": context.step,
    }
    return {key: str(value) for key, value in values.items() if value is not None and value != ""}


def trace_ids() -> tuple[str | None, str | None]:
    """Возвращает hex-строки trace_id/span_id активного OTel-спана, если он есть."""
    span_context = trace.get_current_span().get_span_context()
    if not span_context.is_valid:
        return None, None
    return format(span_context.trace_id, "032x"), format(span_context.span_id, "016x")
