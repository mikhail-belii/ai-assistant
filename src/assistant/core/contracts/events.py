from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field, TypeAdapter

from assistant.core.contracts.messages import Message, ToolCall, Usage
from assistant.core.contracts.tools import RiskLevel, ToolResult


def _now() -> datetime:
    return datetime.now(UTC)


class _Event(BaseModel):
    task_id: str
    at: datetime = Field(default_factory=_now)


class RunStarted(_Event):
    type: Literal["run_started"] = "run_started"
    text: str


class LLMResponded(_Event):
    type: Literal["llm_responded"] = "llm_responded"
    step: int
    model: str
    usage: Usage
    content: str
    tool_calls: list[ToolCall]
    reasoning: str | None = None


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


StopReason = Literal["completed", "max_steps", "token_budget"]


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


AgentEvent = Annotated[
    RunStarted
    | LLMResponded
    | ToolCallStarted
    | ApprovalRequested
    | ApprovalResolved
    | ToolCallFinished
    | RunFinished
    | RunFailed,
    Field(discriminator="type"),
]

AGENT_EVENT_ADAPTER: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)


class EventSink(Protocol):
    async def handle(self, event: AgentEvent) -> None: ...
