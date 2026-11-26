from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from pathlib import Path

from assistant.core.agent.control import RunCancelledError, RunControl
from assistant.core.context import ContextManager, LLMSummarizer, raw_text_tokens
from assistant.core.contracts import (
    AgentEvent,
    ApprovalRequested,
    ApprovalResolved,
    ContextCompacted,
    FinalEvent,
    GenerationSettings,
    LLMClient,
    LLMResponded,
    MemoryStore,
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
from assistant.core.models import ModelResolver, ResolvedModel
from assistant.core.tools import ToolRegistry
from assistant.harness.approvals import ApprovalGate

logger = logging.getLogger(__name__)

SUMMARY_MAX_OUTPUT_TOKENS = 4096

INTERRUPTED_TOOL_RESULT = "Выполнение прервано: задача была остановлена до получения результата."


class Agent:
    def __init__(
        self,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
        settings: GenerationSettings | None = None,
        system_prompt: str = "",
        workdir: Path = Path("."),
        gate: ApprovalGate | None = None,
        sandbox: Sandbox | None = None,
        context: ContextManager | None = None,
        models: ModelResolver | None = None,
        summarize: bool = True,
        summary_model: str | None = None,
        memory_store: MemoryStore | None = None,
        initial_tool_call: Callable[[Task], ToolCall | None] | None = None,
        response_filter: Callable[[str, set[str]], str] | None = None,
    ) -> None:
        if models is None and (llm is None or settings is None):
            raise ValueError("Агенту нужен либо реестр моделей (models), либо llm и settings")
        self._llm = llm
        self._models = models
        self._tools = tools or ToolRegistry()
        self._settings = settings
        self._system_prompt = system_prompt
        self._workdir = workdir
        self._gate = gate or ApprovalGate()
        self._sandbox = sandbox
        self._context = context or ContextManager()
        self._summarize = summarize
        self._summary_model = summary_model
        self._memory_store = memory_store
        self._initial_tool_call = initial_tool_call
        self._response_filter = response_filter

    @property
    def tools(self) -> ToolRegistry:
        return self._tools

    @property
    def context(self) -> ContextManager:
        return self._context

    @property
    def sandbox(self) -> Sandbox | None:
        return self._sandbox

    async def run(
        self,
        task: Task,
        history: Sequence[Message] = (),
        control: RunControl | None = None,
    ) -> AsyncGenerator[AgentEvent]:
        control = control or RunControl()
        try:
            model = self._resolve_model(task)
        except Exception as e:
            yield RunStarted(task_id=task.id, text=task.text, model=task.model or "")
            yield RunFailed(task_id=task.id, error=str(e), steps=0, usage=Usage())
            return

        system_prompt = await self._context.build_system_prompt(self._system_prompt, task)
        yield RunStarted(
            task_id=task.id, text=task.text, system_prompt=system_prompt, model=model.name
        )

        user_message = Message.user(task.text)
        messages = [Message.system(system_prompt), *history, user_message]
        history_end = 1 + len(history)
        new_messages = [user_message]
        ctx = ToolContext(
            task=task, workdir=self._workdir, sandbox=self._sandbox, memory_store=self._memory_store
        )
        specs = self._tools.specs()
        overhead = raw_text_tokens(json.dumps([s.model_dump() for s in specs], ensure_ascii=False))
        summary_state = self._context.initial_state(task.session_id, history)
        summarizer = self._make_summarizer(model) if self._summarize else None
        usage = Usage()
        step = 0
        initial_call = self._initial_tool_call(task) if self._initial_tool_call else None
        used_tools: set[str] = {initial_call.name} if initial_call else set()

        try:
            while True:
                control.raise_if_cancelled()
                stop = self._budget_exceeded(task, step, usage)
                if stop is not None:
                    yield RunFinished(
                        task_id=task.id,
                        answer="",
                        stop_reason=stop,
                        steps=step,
                        usage=usage,
                        new_messages=repair_history(new_messages),
                    )
                    return

                step += 1
                prefetched = initial_call is not None
                if initial_call is not None:
                    reply = Message.assistant(tool_calls=[initial_call])
                    initial_call = None
                else:
                    prepared = await control.guard(
                        self._context.prepare(
                            messages,
                            history_end,
                            limits=model.limits,
                            model=model.name,
                            overhead=overhead,
                            state=summary_state,
                            summarizer=summarizer,
                        )
                    )
                    usage = usage + prepared.summary_usage
                    if prepared.changed:
                        yield ContextCompacted(
                            task_id=task.id,
                            step=step,
                            tokens_before=prepared.tokens_before,
                            tokens_after=prepared.tokens_after,
                            compacted_results=prepared.compacted_results,
                            dropped_messages=prepared.dropped_messages,
                            method=prepared.method,
                            summarized_messages=prepared.summarized_messages,
                            usage=prepared.summary_usage,
                        )
                    try:
                        response = await control.guard(
                            model.client.complete(prepared.messages, specs, model.settings)
                        )
                    except RunCancelledError:
                        raise
                    except Exception as e:
                        yield RunFailed(
                            task_id=task.id,
                            error=f"{type(e).__name__}: {e}",
                            steps=step,
                            usage=usage,
                            new_messages=repair_history(new_messages),
                        )
                        return

                    usage = usage + response.usage
                    self._context.counter.calibrate(
                        model.name, prepared.raw_tokens, response.usage.input_tokens
                    )
                    reply = response.message
                    reasoning = response.reasoning
                    if self._response_filter is not None:
                        used_tools.update(call.name for call in reply.tool_calls)
                        reply = reply.model_copy(
                            update={"content": self._response_filter(reply.content, used_tools)}
                        )
                        if reasoning is not None:
                            reasoning = self._response_filter(reasoning, used_tools)
                    messages.append(reply)
                    new_messages.append(reply)
                    yield LLMResponded(
                        task_id=task.id,
                        step=step,
                        model=response.model,
                        usage=response.usage,
                        content=reply.content,
                        tool_calls=reply.tool_calls,
                        reasoning=reasoning,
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
                        decision = await control.guard(self._gate.ask(task, call, risk))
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

                outcomes = await control.guard(
                    asyncio.gather(
                        *(
                            self._execute(call, ctx, refused.get(i))
                            for i, call in enumerate(reply.tool_calls)
                        )
                    )
                )

                for call, (result, duration_ms) in zip(reply.tool_calls, outcomes, strict=True):
                    if prefetched:
                        # No model-generated tool call exists for this result. Some providers
                        # require reasoning metadata for every assistant tool call in history.
                        evidence = json.dumps(
                            {
                                "tool": call.name,
                                "is_error": result.is_error,
                                "content": result.content,
                            },
                            ensure_ascii=False,
                        )
                        messages[-1] = Message.user(
                            f"{user_message.content}\n\n"
                            f"Данные предварительного вызова инструмента:\n{evidence}"
                        )
                    else:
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
        except RunCancelledError:
            yield RunFinished(
                task_id=task.id,
                answer="",
                stop_reason="cancelled",
                steps=step,
                usage=usage,
                new_messages=repair_history(new_messages),
            )
        finally:
            self._context.remember(task.session_id, summary_state, messages)

    async def run_to_end(
        self,
        task: Task,
        history: Sequence[Message] = (),
        control: RunControl | None = None,
    ) -> FinalEvent:
        async for event in self.run(task, history, control):
            if isinstance(event, RunFinished | RunFailed):
                return event
        raise RuntimeError("Агентный цикл завершился без финального события")

    def _make_summarizer(self, model: ResolvedModel) -> LLMSummarizer:
        target = model
        if self._summary_model and self._models is not None:
            try:
                target = self._models.resolve(self._summary_model)
            except Exception:
                logger.warning(
                    "Модель для сводок '%s' недоступна, использую %s",
                    self._summary_model,
                    model.name,
                )
        settings = target.settings.model_copy(
            update={"temperature": 0.2, "max_output_tokens": SUMMARY_MAX_OUTPUT_TOKENS}
        )
        return LLMSummarizer(target.client, settings)

    def _resolve_model(self, task: Task) -> ResolvedModel:
        if self._models is not None:
            return self._models.resolve(task.model)
        if self._llm is None or self._settings is None:
            raise RuntimeError("Модель не настроена")
        return ResolvedModel(
            name=self._settings.model,
            client=self._llm,
            settings=self._settings,
            limits=self._context.limits,
        )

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


def repair_history(messages: Sequence[Message]) -> list[Message]:
    answered = {m.tool_call_id for m in messages if m.role == "tool"}
    repaired = list(messages)
    for message in messages:
        for call in message.tool_calls:
            if call.id not in answered:
                repaired.append(Message.tool(call.id, INTERRUPTED_TOOL_RESULT))
                answered.add(call.id)
    return repaired


def _denial_text(reason: str) -> str:
    text = "Пользователь отклонил это действие"
    if reason:
        text += f". Причина: {reason}"
    return (
        text
        + ". Не пытайся выполнить его другим способом; продолжай без него или спроси пользователя."
    )
