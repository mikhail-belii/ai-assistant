from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from assistant.core.contracts import (
    AgentEvent,
    Decision,
    GenerationSettings,
    LLMResponse,
    Message,
    RiskLevel,
    Task,
    Tool,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolSpec,
    Usage,
)


def reply_text(text: str, usage: Usage | None = None) -> LLMResponse:
    return LLMResponse(message=Message.assistant(text), usage=usage or Usage(), model="fake")


def reply_tool_calls(*calls: ToolCall, text: str = "", usage: Usage | None = None) -> LLMResponse:
    return LLMResponse(
        message=Message.assistant(text, list(calls)), usage=usage or Usage(), model="fake"
    )


def call(name: str, call_id: str = "call_1", **arguments: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


@dataclass
class RecordedRequest:
    messages: list[Message]
    tools: list[ToolSpec]
    settings: GenerationSettings


class ScriptExhaustedError(AssertionError):
    pass


class FakeLLMClient:
    def __init__(self, script: Iterable[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self.requests: list[RecordedRequest] = []

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        settings: GenerationSettings,
    ) -> LLMResponse:
        self.requests.append(
            RecordedRequest(
                messages=[m.model_copy(deep=True) for m in messages],
                tools=list(tools),
                settings=settings,
            )
        )
        if not self._script:
            raise ScriptExhaustedError("FakeLLMClient: сценарий ответов закончился")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class EchoArgs(BaseModel):
    text: str


class EchoTool(Tool[EchoArgs]):
    name = "echo"
    description = "Вернуть переданный текст без изменений."
    args_model = EchoArgs

    def __init__(self) -> None:
        self.calls: list[EchoArgs] = []

    async def run(self, args: EchoArgs, ctx: ToolContext) -> ToolResult:
        self.calls.append(args)
        return ToolResult.ok(args.text)


class DangerousEchoTool(EchoTool):
    name = "dangerous_echo"
    description = "То же, что echo, но считается опасным и требует подтверждения."
    risk = RiskLevel.DANGEROUS


@dataclass
class ApprovalRequest:
    task: Task
    call: ToolCall
    risk: RiskLevel


class ScriptedApprovalHandler:
    def __init__(self, decisions: Iterable[Decision]) -> None:
        self._decisions = list(decisions)
        self.requests: list[ApprovalRequest] = []

    async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
        self.requests.append(ApprovalRequest(task=task, call=call, risk=risk))
        if not self._decisions:
            raise ScriptExhaustedError("ScriptedApprovalHandler: решения закончились")
        return self._decisions.pop(0)


class RecordingEventSink:
    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    async def handle(self, event: AgentEvent) -> None:
        self.events.append(event)

    def types(self) -> list[str]:
        return [e.type for e in self.events]
