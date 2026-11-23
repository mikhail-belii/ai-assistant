from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from assistant.core.contracts import (
    AgentEvent,
    Decision,
    GenerationSettings,
    LLMResponse,
    MemoryItem,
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


class ScriptedByTaskLLM:
    def __init__(
        self,
        scripts: dict[str, list[LLMResponse | Exception]],
        delay_s: float = 0.0,
    ) -> None:
        self._scripts = {task: list(script) for task, script in scripts.items()}
        self._delay_s = delay_s
        self.calls: list[str] = []

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        settings: GenerationSettings,
    ) -> LLMResponse:
        task_text = next(m.content for m in reversed(messages) if m.role == "user")
        self.calls.append(task_text)
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        script = self._scripts.get(task_text)
        if not script:
            raise ScriptExhaustedError(f"Нет ответов для задачи '{task_text}'")
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class SleepArgs(BaseModel):
    seconds: float


class SleepTool(Tool[SleepArgs]):
    name = "sleep"
    description = "Подождать указанное число секунд."
    args_model = SleepArgs

    async def run(self, args: SleepArgs, ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(args.seconds)
        return ToolResult.ok("проснулся")


class InMemoryMemoryStore:
    def __init__(self, items: Iterable[MemoryItem] = ()) -> None:
        self.items: list[MemoryItem] = list(items)

    async def recall(self, query: str, limit: int = 5) -> list[MemoryItem]:
        words = {w.lower().strip(".,!?:;") for w in query.split() if len(w) > 2}
        scored: list[tuple[float, int, MemoryItem]] = []
        for index, item in enumerate(self.items):
            score = 0.0
            item_words = {w.lower().strip(".,!?:;") for w in item.text.split()}
            # Word overlap
            if words:
                overlap = len(words & item_words)
                score += overlap
            # Tag match
            item_tags = {t.lower() for t in item.tags}
            tag_overlap = len(words & item_tags)
            score += tag_overlap * 2
            # Category bonus
            if item.category != "general":
                score += 0.5
            if score > 0:
                scored.append((score, index, item))
        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        result: list[MemoryItem] = []
        for score, _, item in scored[:limit]:
            item_with_score = item.model_copy()
            item_with_score.score = score
            result.append(item_with_score)
        return result

    async def remember(self, item: MemoryItem) -> None:
        self.items.append(item)

    async def forget_by_query(self, query: str, limit: int = 10) -> int:
        matching = await self.recall(query, limit=limit)
        if not matching:
            return 0
        ids_to_remove = {item.id for item in matching}
        self.items = [item for item in self.items if item.id not in ids_to_remove]
        return len(matching)

    async def clear_all(self) -> int:
        count = len(self.items)
        self.items.clear()
        return count
