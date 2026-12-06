from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field, TypeAdapter

from assistant.core.contracts.messages import Message, ToolCall, Usage
from assistant.core.contracts.tasks import TaskSource
from assistant.core.contracts.tools import RiskLevel, ToolResult


def _now() -> datetime:
    return datetime.now(UTC)


class _Event(BaseModel):
    task_id: str
    at: datetime = Field(default_factory=_now)


class TaskQueued(_Event):
    type: Literal["task_queued"] = "task_queued"
    source: TaskSource
    position: int


class TaskPaused(_Event):
    type: Literal["task_paused"] = "task_paused"
    reason: str


class TaskResumed(_Event):
    type: Literal["task_resumed"] = "task_resumed"


class RunStarted(_Event):
    type: Literal["run_started"] = "run_started"
    text: str
    system_prompt: str = ""
    # Динамические данные (сейчас — найденные воспоминания) отправляются модели
    # отдельным сообщением и не смешиваются со статическим системным промптом.
    memory_context: str = ""
    model: str = ""


class ContextCompacted(_Event):
    type: Literal["context_compacted"] = "context_compacted"
    step: int
    tokens_before: int
    tokens_after: int
    compacted_results: int
    dropped_messages: int
    method: Literal["summary", "truncate"] | None = None
    summarized_messages: int = 0
    usage: Usage = Field(default_factory=Usage)
    # Модель суммаризации для корректной оценки стоимости (по умолчанию — агент).
    model: str = ""


class LLMResponded(_Event):
    type: Literal["llm_responded"] = "llm_responded"
    step: int
    model: str
    usage: Usage
    content: str
    tool_calls: list[ToolCall]
    reasoning: str | None = None
    # Добавлено с дефолтом для обратной совместимости контрактов.
    duration_ms: int = 0


class ToolCallStarted(_Event):
    type: Literal["tool_call_started"] = "tool_call_started"
    step: int
    call: ToolCall


class ApprovalRequested(_Event):
    type: Literal["approval_requested"] = "approval_requested"
    step: int
    call: ToolCall
    risk: RiskLevel


class ApprovalResolved(_Event):
    type: Literal["approval_resolved"] = "approval_resolved"
    step: int
    call: ToolCall
    approved: bool
    reason: str
    decided_by: Literal["policy", "handler"]


class ToolCallFinished(_Event):
    type: Literal["tool_call_finished"] = "tool_call_finished"
    step: int
    call: ToolCall
    result: ToolResult
    duration_ms: int


class InjectionDetected(_Event):
    """В недоверенном выводе найдены признаки prompt injection."""

    type: Literal["injection_detected"] = "injection_detected"
    step: int
    # Где сработала проверка: tool_output, memory_recall, memory_write.
    origin: str
    tool: str = ""
    severity: str = "high"
    reasons: list[str] = Field(default_factory=list[str])


StopReason = Literal["completed", "max_steps", "token_budget", "cancelled"]


class RunFinished(_Event):
    type: Literal["run_finished"] = "run_finished"
    answer: str
    stop_reason: StopReason
    steps: int
    usage: Usage
    new_messages: list[Message]


class RunFailed(_Event):
    type: Literal["run_failed"] = "run_failed"
    error: str
    steps: int
    usage: Usage
    new_messages: list[Message] = Field(default_factory=list[Message])


FinalEvent = RunFinished | RunFailed


AgentEvent = Annotated[
    TaskQueued
    | TaskPaused
    | TaskResumed
    | RunStarted
    | ContextCompacted
    | LLMResponded
    | ToolCallStarted
    | ApprovalRequested
    | ApprovalResolved
    | ToolCallFinished
    | InjectionDetected
    | RunFinished
    | RunFailed,
    Field(discriminator="type"),
]

AGENT_EVENT_ADAPTER: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)


class EventSink(Protocol):
    async def handle(self, event: AgentEvent) -> None: ...
