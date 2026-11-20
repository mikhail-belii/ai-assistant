from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

from assistant.core.contracts import (
    AgentEvent,
    ApprovalRequested,
    ApprovalResolved,
    GenerationSettings,
    LLMClient,
    LLMResponded,
    Message,
    RunFailed,
    RunFinished,
    RunStarted,
    Sandbox,
    StopReason,
    Task,
    ToolCall,
    ToolCallFinished,
    ToolCallStarted,
    ToolContext,
    ToolResult,
    Usage,
)
from assistant.core.tools import ToolRegistry
from assistant.harness.approvals import ApprovalGate


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        settings: GenerationSettings,
        system_prompt: str,
        workdir: Path,
        gate: ApprovalGate | None = None,
        sandbox: Sandbox | None = None,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._settings = settings
        self._system_prompt = system_prompt
        self._workdir = workdir
        self._gate = gate or ApprovalGate()
        self._sandbox = sandbox

    async def run(self, task: Task, history: Sequence[Message] = ()) -> AsyncIterator[AgentEvent]:
        yield RunStarted(task_id=task.id, text=task.text)

        user_message = Message.user(task.text)
        messages = [Message.system(self._system_prompt), *history, user_message]
        new_messages = [user_message]
        ctx = ToolContext(task=task, workdir=self._workdir, sandbox=self._sandbox)
        specs = self._tools.specs()
        usage = Usage()
        step = 0

        while True:
            stop = self._budget_exceeded(task, step, usage)
            if stop is not None:
                yield RunFinished(
                    task_id=task.id,
                    answer="",
                    stop_reason=stop,
                    steps=step,
                    usage=usage,
                    new_messages=new_messages,
                )
                return

            step += 1
            try:
                response = await self._llm.complete(messages, specs, self._settings)
            except Exception as e:
                yield RunFailed(
                    task_id=task.id, error=f"{type(e).__name__}: {e}", steps=step, usage=usage
                )
                return

            usage = usage + response.usage
            reply = response.message
            messages.append(reply)
            new_messages.append(reply)
            yield LLMResponded(
                task_id=task.id,
                step=step,
                model=response.model,
                usage=response.usage,
                content=reply.content,
                tool_calls=reply.tool_calls,
                reasoning=response.reasoning,
            )

            if not reply.tool_calls:
                yield RunFinished(
                    task_id=task.id,
                    answer=reply.content,
                    stop_reason="completed",
                    steps=step,
                    usage=usage,
                    new_messages=new_messages,
                )
                return

            for call in reply.tool_calls:
                yield ToolCallStarted(task_id=task.id, step=step, call=call)

            refused: dict[int, ToolResult] = {}
            for index, call in enumerate(reply.tool_calls):
                tool = self._tools.get(call.name)
                risk = tool.risk if tool is not None else None
                verdict = self._gate.evaluate(task, call, risk)
                if verdict.kind == "deny":
                    refused[index] = ToolResult.error(f"Действие запрещено: {verdict.reason}.")
                    yield ApprovalResolved(
                        task_id=task.id,
                        step=step,
                        call=call,
                        approved=False,
                        reason=verdict.reason,
                        decided_by="policy",
                    )
                elif verdict.kind == "ask" and risk is not None:
                    yield ApprovalRequested(task_id=task.id, step=step, call=call, risk=risk)
                    decision = await self._gate.ask(task, call, risk)
                    yield ApprovalResolved(
                        task_id=task.id,
                        step=step,
                        call=call,
                        approved=decision.approved,
                        reason=decision.reason,
                        decided_by="handler",
                    )
                    if not decision.approved:
                        refused[index] = ToolResult.error(_denial_text(decision.reason))

            outcomes = await asyncio.gather(
                *(
                    self._execute(call, ctx, refused.get(i))
                    for i, call in enumerate(reply.tool_calls)
                )
            )

            for call, (result, duration_ms) in zip(reply.tool_calls, outcomes, strict=True):
                tool_message = Message.tool(call.id, result.content)
                messages.append(tool_message)
                new_messages.append(tool_message)
                yield ToolCallFinished(
                    task_id=task.id,
                    step=step,
                    call=call,
                    result=result,
                    duration_ms=duration_ms,
                )

    async def run_to_end(
        self, task: Task, history: Sequence[Message] = ()
    ) -> RunFinished | RunFailed:
        async for event in self.run(task, history):
            if isinstance(event, RunFinished | RunFailed):
                return event
        raise RuntimeError("Агентный цикл завершился без финального события")

    async def _execute(
        self, call: ToolCall, ctx: ToolContext, refused: ToolResult | None
    ) -> tuple[ToolResult, int]:
        if refused is not None:
            return refused, 0
        started = time.perf_counter()
        result = await self._tools.execute(call, ctx)
        return result, int((time.perf_counter() - started) * 1000)

    @staticmethod
    def _budget_exceeded(task: Task, step: int, usage: Usage) -> StopReason | None:
        if step >= task.budget.max_steps:
            return "max_steps"
        limit = task.budget.max_total_tokens
        if limit is not None and usage.total_tokens >= limit:
            return "token_budget"
        return None


def _denial_text(reason: str) -> str:
    text = "Пользователь отклонил это действие"
    if reason:
        text += f". Причина: {reason}"
    return (
        text
        + ". Не пытайся выполнить его другим способом; продолжай без него или спроси пользователя."
    )
