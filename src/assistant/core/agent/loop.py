from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from opentelemetry.util.types import AttributeValue

from assistant.core.agent.control import RunCancelledError, RunControl
from assistant.core.context import ContextManager, LLMSummarizer, estimate_tokens, raw_text_tokens
from assistant.core.context.manager import SummaryState
from assistant.core.contracts import (
    AgentEvent,
    ApprovalRequested,
    ApprovalResolved,
    ContextCompacted,
    FinalEvent,
    GenerationSettings,
    InjectionDetected,
    LLMClient,
    LLMResponded,
    LLMResponse,
    MemoryStore,
    Message,
    RiskLevel,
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
from assistant.core.security import InjectionScan, annotate_untrusted, log_detection
from assistant.core.tools import ToolRegistry
from assistant.harness.approvals import ApprovalGate
from assistant.observability.attributes import (
    llm_span_attributes,
    provider_from_base_url,
    usage_attributes,
)
from assistant.observability.context import bind_task_context, update_task_context

logger = logging.getLogger(__name__)

SUMMARY_MAX_OUTPUT_TOKENS = 4096

INTERRUPTED_TOOL_RESULT = "Выполнение прервано: задача была остановлена до получения результата."


def _inject_memory_context(
    messages: list[Message], memory_context: str, user_message: Message
) -> list[Message]:
    """Вставить память отдельным system-сообщением прямо перед репликой задачи."""
    if not memory_context:
        return messages
    result = list(messages)
    index = next((i for i, message in enumerate(result) if message is user_message), None)
    if index is None:
        index = next(
            (
                i
                for i in range(len(result) - 1, -1, -1)
                if result[i].role == "user" and result[i].content == user_message.content
            ),
            len(result),
        )
    result.insert(index, Message.system(memory_context))
    return result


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
        web_call_limit: int | None = None,
        initial_tool_call: Callable[[Task], ToolCall | None] | None = None,
        response_filter: Callable[[str, set[str]], str] | None = None,
        injection_guard: bool = True,
        calendar_tools: frozenset[str] = frozenset(),
        calendar_prompt: Callable[[], str] | None = None,
        github_tools: frozenset[str] = frozenset(),
        github_prompt: Callable[[], str] | None = None,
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
        self._web_call_limit = web_call_limit
        self._response_filter = response_filter
        self._injection_guard = injection_guard
        self._private_tools = {"calendar": calendar_tools, "github": github_tools}
        self._restricted_tools = calendar_tools | github_tools
        self._private_prompts = {"calendar": calendar_prompt, "github": github_prompt}

    @property
    def tools(self) -> ToolRegistry:
        return self._tools

    @property
    def context(self) -> ContextManager:
        return self._context

    @property
    def sandbox(self) -> Sandbox | None:
        return self._sandbox

    def set_sandbox(self, sandbox: Sandbox | None) -> None:
        """Подменить песочницу на лету (например, переключить local/docker)."""
        self._sandbox = sandbox

    def _guard_tool_output(self, tool_name: str, content: str) -> tuple[str, InjectionScan]:
        """Пометить вывод инструмента, если в нём есть попытка внедрения инструкций."""
        if not self._injection_guard or not content:
            return content, InjectionScan()
        guarded, scan = annotate_untrusted(content, tool_name)
        log_detection(scan, origin="tool_output", tool=tool_name)
        return guarded, scan

    async def run(
        self,
        task: Task,
        history: Sequence[Message] = (),
        control: RunControl | None = None,
        *,
        resolved_model: ResolvedModel | None = None,
    ) -> AsyncGenerator[AgentEvent]:
        control = control or RunControl()
        tracer = trace.get_tracer(__name__)
        integration = task.private_integration
        private = integration is not None
        scope_tools = self._private_tools[integration] if integration is not None else None

        def tool_allowed(name: str) -> bool:
            if scope_tools is not None:
                return name in scope_tools
            return name not in self._restricted_tools

        with bind_task_context(
            task_id=task.id,
            session_id=task.session_id,
            source=task.source,
            interface=task.interface,
            private=private,
        ):
            run_span = tracer.start_span(
                "assistant.run",
                attributes={
                    "assistant.task.id": task.id,
                    "assistant.session.id": task.session_id,
                },
            )
            try:
                try:
                    with trace.use_span(run_span, end_on_exit=False):
                        model = resolved_model or self._resolve_model(task)
                        update_task_context(model=model.settings.model, model_profile=model.name)
                        logger.info(
                            "Выбрана модель %s (профиль %s)", model.settings.model, model.name
                        )
                except Exception as e:
                    run_span.set_status(Status(StatusCode.ERROR, type(e).__name__))
                    yield RunStarted(task_id=task.id, text=task.text, model=task.model or "")
                    yield RunFailed(task_id=task.id, error=str(e), steps=0, usage=Usage())
                    return

                available = [spec for spec in self._tools.specs() if tool_allowed(spec.name)]
                if integration is not None:
                    resource = "календарю" if integration == "calendar" else "GitHub"
                    if task.source != "owner" or not available:
                        if integration == "calendar":
                            answer = "Личный календарь доступен владельцу после подключения."
                        elif task.source != "owner":
                            answer = "Операции GitHub MCP доступны только по поручению владельца."
                        else:
                            answer = "GitHub MCP недоступен. Проверьте /github status."
                        yield RunFinished(
                            task_id=task.id,
                            answer=answer,
                            stop_reason="completed",
                            steps=0,
                            usage=Usage(),
                            new_messages=[],
                        )
                        return
                    destination = urlsplit(model.base_url)
                    hostname = destination.hostname or "локальный профиль"
                    if destination.scheme == "http" and hostname not in {
                        "localhost",
                        "127.0.0.1",
                        "::1",
                    }:
                        yield RunFinished(
                            task_id=task.id,
                            answer="Для доступа выберите модель с HTTPS или локальную модель.",
                            stop_reason="completed",
                            steps=0,
                            usage=Usage(),
                            new_messages=[],
                        )
                        return
                    access = ToolCall(
                        id=f"{task.id}-{integration}",
                        name=f"{integration}_access",
                        arguments={"model": model.name, "host": hostname},
                    )
                    yield ApprovalRequested(
                        task_id=task.id, step=0, call=access, risk=RiskLevel.DANGEROUS
                    )
                    try:
                        decision = await control.guard(
                            self._gate.ask(task, access, RiskLevel.DANGEROUS)
                        )
                    except RunCancelledError:
                        yield RunFinished(
                            task_id=task.id,
                            answer="",
                            stop_reason="cancelled",
                            steps=0,
                            usage=Usage(),
                            new_messages=[],
                        )
                        return
                    yield ApprovalResolved(
                        task_id=task.id,
                        step=0,
                        call=access,
                        approved=decision.approved,
                        reason=decision.reason,
                        decided_by="handler",
                    )
                    if not decision.approved:
                        yield RunFinished(
                            task_id=task.id,
                            answer=f"Доступ к {resource} отклонён.",
                            stop_reason="completed",
                            steps=0,
                            usage=Usage(),
                            new_messages=[],
                        )
                        return

                with (
                    trace.use_span(run_span, end_on_exit=False),
                    tracer.start_as_current_span("assistant.context.build"),
                ):
                    prompt = self._private_prompts[integration] if integration else None
                    system_prompt = (
                        prompt()
                        if prompt is not None
                        else await self._context.build_system_prompt(self._system_prompt, task)
                    )
                    memory_context = (
                        "" if private else await self._context.build_memory_context(task)
                    )
                yield RunStarted(
                    task_id=task.id,
                    text=task.text,
                    system_prompt=system_prompt,
                    memory_context=memory_context,
                    model=model.name,
                )

                user_message = Message.user(task.text)
                messages = [Message.system(system_prompt), *history, user_message]
                history_end = 1 + len(history)
                new_messages = [user_message]
                ctx = ToolContext(
                    task=task,
                    workdir=self._workdir,
                    sandbox=self._sandbox,
                    memory_store=self._memory_store,
                )
                web_remaining = self._web_call_limit
                web_names = {"web_search", "web_read"}
                specs = available
                overhead = raw_text_tokens(
                    json.dumps([s.model_dump() for s in specs], ensure_ascii=False)
                )
                if memory_context:
                    overhead += estimate_tokens([Message.system(memory_context)])
                summary_state = (
                    SummaryState()
                    if private
                    else self._context.initial_state(task.session_id, history)
                )
                summarizer = (
                    self._make_summarizer(model) if self._summarize and not private else None
                )
                usage = Usage()
                step = 0
                provider = provider_from_base_url(model.base_url)
                update_task_context(provider=provider)
                initial_call = (
                    self._initial_tool_call(task)
                    if self._initial_tool_call and not private
                    else None
                )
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
                        update_task_context(step=step)
                        with trace.use_span(run_span, end_on_exit=False):
                            step_span = tracer.start_span(
                                "assistant.step", attributes={"assistant.step": step}
                            )
                        try:
                            prefetched = initial_call is not None
                            if prefetched:
                                assert initial_call is not None
                                reply = Message.assistant(tool_calls=[initial_call])
                                initial_call = None
                            else:
                                with (
                                    trace.use_span(run_span, end_on_exit=False),
                                    trace.use_span(step_span, end_on_exit=False),
                                ):
                                    with tracer.start_as_current_span(
                                        "assistant.context.prepare"
                                    ) as prepare_span:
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
                                        prepare_span.set_attribute(
                                            "assistant.context.tokens_before",
                                            prepared.tokens_before,
                                        )
                                        prepare_span.set_attribute(
                                            "assistant.context.tokens_after", prepared.tokens_after
                                        )
                                        prepare_span.set_attribute(
                                            "assistant.context.dropped_messages",
                                            prepared.dropped_messages,
                                        )
                                        prepare_span.set_attribute(
                                            "assistant.context.compacted_results",
                                            prepared.compacted_results,
                                        )
                                        if prepared.method:
                                            prepare_span.set_attribute(
                                                "assistant.context.method", prepared.method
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
                                        model=prepared.summary_model,
                                    )

                                llm_attrs: dict[str, AttributeValue] = llm_span_attributes(
                                    model=model.settings.model,
                                    provider=provider,
                                    model_profile=model.name,
                                )
                                response: LLMResponse | None = None
                                llm_error: Exception | None = None
                                llm_duration_ms = 0
                                with (
                                    trace.use_span(run_span, end_on_exit=False),
                                    trace.use_span(step_span, end_on_exit=False),
                                    tracer.start_as_current_span(
                                        "llm.generate", attributes=llm_attrs
                                    ) as llm_span,
                                ):
                                    llm_started = time.perf_counter()
                                    try:
                                        request_messages = _inject_memory_context(
                                            prepared.messages, memory_context, user_message
                                        )
                                        response = await control.guard(
                                            model.client.complete(
                                                request_messages, specs, model.settings
                                            )
                                        )
                                    except RunCancelledError:
                                        raise
                                    except Exception as e:
                                        llm_error = e
                                        trace.get_current_span().set_status(
                                            Status(StatusCode.ERROR, type(e).__name__)
                                        )
                                        run_span.set_status(
                                            Status(StatusCode.ERROR, type(e).__name__)
                                        )
                                        logger.warning(
                                            "LLM-запрос завершился ошибкой: %s", type(e).__name__
                                        )
                                    else:
                                        llm_duration_ms = int(
                                            (time.perf_counter() - llm_started) * 1000
                                        )
                                        assert response is not None
                                        llm_span.set_attributes(usage_attributes(response.usage))
                                        llm_span.set_attribute(
                                            "assistant.llm.duration_ms", llm_duration_ms
                                        )

                                if llm_error is not None:
                                    yield RunFailed(
                                        task_id=task.id,
                                        error=(
                                            "Выбранная модель не обработала приватный запрос."
                                            if private
                                            else f"{type(llm_error).__name__}: {llm_error}"
                                        ),
                                        steps=step,
                                        usage=usage,
                                        new_messages=repair_history(new_messages),
                                    )
                                    return
                                assert response is not None
                                usage = usage + response.usage
                                self._context.counter.calibrate(
                                    model.name, prepared.raw_tokens, response.usage.input_tokens
                                )
                                reply = response.message
                                reasoning = response.reasoning
                                if self._response_filter is not None and not private:
                                    used_tools.update(call.name for call in reply.tool_calls)
                                    reply = reply.model_copy(
                                        update={
                                            "content": self._response_filter(
                                                reply.content, used_tools
                                            )
                                        }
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
                                    duration_ms=llm_duration_ms,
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
                            calls = list(reply.tool_calls)
                            risks: dict[str, str] = {}
                            for index, call in enumerate(calls):
                                if not tool_allowed(call.name):
                                    reason = (
                                        "В приватной задаче разрешены только инструменты "
                                        "выбранной интеграции."
                                        if private
                                        else "Используйте /calendar ask или /github ask."
                                    )
                                    refused[index] = ToolResult.error(reason)
                                    continue
                                if web_remaining is not None and call.name in web_names:
                                    if web_remaining == 0:
                                        refused[index] = ToolResult.error(
                                            "Лимит веб-поиска исчерпан. Ответь по прочитанным "
                                            "источникам и укажи, чего не удалось проверить."
                                        )
                                        continue
                                    web_remaining -= 1
                                    if not web_remaining:
                                        specs = [s for s in available if s.name not in web_names]
                                tool = self._tools.get(call.name)
                                risk = tool.risk if tool is not None else None
                                private_write = private and risk == RiskLevel.DANGEROUS
                                if private_write:
                                    args = self._tools.validate_arguments(call)
                                    if isinstance(args, ToolResult):
                                        refused[index] = args
                                        continue
                                    call = call.model_copy(
                                        update={"arguments": args.model_dump(mode="json")}
                                    )
                                    calls[index] = call
                                if risk is not None:
                                    risks[call.name] = str(risk)
                                with (
                                    trace.use_span(run_span, end_on_exit=False),
                                    trace.use_span(step_span, end_on_exit=False),
                                ):
                                    approval_span = tracer.start_span(
                                        "assistant.approval",
                                        attributes={
                                            "assistant.tool.name": call.name,
                                            "assistant.tool.risk": str(risk) if risk else "none",
                                        },
                                    )
                                    with trace.use_span(approval_span, end_on_exit=False):
                                        verdict = self._gate.evaluate(
                                            task, call, risk, require_approval=private_write
                                        )
                                    approval_span.set_attribute(
                                        "assistant.approval.decided_by", "policy"
                                    )
                                    approval_span.set_attribute(
                                        "assistant.approval.approved", verdict.kind == "allow"
                                    )
                                    approval_span.end()

                                if verdict.kind == "deny":
                                    refused[index] = ToolResult.error(
                                        f"Действие запрещено: {verdict.reason}."
                                    )
                                    logger.info("Подтверждение отклонено политикой: %s", call.name)
                                    yield ApprovalResolved(
                                        task_id=task.id,
                                        step=step,
                                        call=call,
                                        approved=False,
                                        reason=verdict.reason,
                                        decided_by="policy",
                                    )
                                elif verdict.kind == "ask" and risk is not None:
                                    yield ApprovalRequested(
                                        task_id=task.id, step=step, call=call, risk=risk
                                    )
                                    with (
                                        trace.use_span(run_span, end_on_exit=False),
                                        trace.use_span(step_span, end_on_exit=False),
                                    ):
                                        ask_span = tracer.start_span(
                                            "assistant.approval",
                                            attributes={
                                                "assistant.tool.name": call.name,
                                                "assistant.tool.risk": str(risk),
                                            },
                                        )
                                        with trace.use_span(ask_span, end_on_exit=False):
                                            decision = await control.guard(
                                                self._gate.ask(task, call, risk)
                                            )
                                        ask_span.set_attribute(
                                            "assistant.approval.approved", decision.approved
                                        )
                                        ask_span.set_attribute(
                                            "assistant.approval.decided_by", "handler"
                                        )
                                        ask_span.end()
                                    if not decision.approved:
                                        logger.info(
                                            "Подтверждение отклонено владельцем: %s", call.name
                                        )
                                        refused[index] = ToolResult.error(
                                            _denial_text(decision.reason)
                                        )
                                    yield ApprovalResolved(
                                        task_id=task.id,
                                        step=step,
                                        call=call,
                                        approved=decision.approved,
                                        reason=decision.reason,
                                        decided_by="handler",
                                    )

                            with (
                                trace.use_span(run_span, end_on_exit=False),
                                trace.use_span(step_span, end_on_exit=False),
                            ):
                                outcomes = await control.guard(
                                    asyncio.gather(
                                        *(
                                            self._execute(
                                                call, ctx, refused.get(i), risks.get(call.name)
                                            )
                                            for i, call in enumerate(calls)
                                        )
                                    )
                                )

                            for call, (result, duration_ms) in zip(calls, outcomes, strict=True):
                                tool_content, injection = self._guard_tool_output(
                                    call.name, result.content
                                )
                                if injection.detected:
                                    yield InjectionDetected(
                                        task_id=task.id,
                                        step=step,
                                        origin="tool_output",
                                        tool=call.name,
                                        severity=injection.severity,
                                        reasons=list(injection.reasons),
                                    )
                                if prefetched:
                                    # У предварительного вызова нет message от модели.
                                    evidence = json.dumps(
                                        {
                                            "tool": call.name,
                                            "is_error": result.is_error,
                                            "content": tool_content,
                                        },
                                        ensure_ascii=False,
                                    )
                                    messages[-1] = Message.user(
                                        f"{user_message.content}\n\n"
                                        f"Данные предварительного вызова инструмента:\n{evidence}"
                                    )
                                else:
                                    tool_message = Message.tool(call.id, tool_content)
                                    messages.append(tool_message)
                                    new_messages.append(tool_message)
                                yield ToolCallFinished(
                                    task_id=task.id,
                                    step=step,
                                    call=call,
                                    result=result,
                                    duration_ms=duration_ms,
                                )
                        finally:
                            step_span.end()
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
                    if not private:
                        self._context.remember(task.session_id, summary_state, messages)
            finally:
                run_span.end()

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
        return LLMSummarizer(target.client, settings, base_url=target.base_url)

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
        self,
        call: ToolCall,
        ctx: ToolContext,
        refused: ToolResult | None,
        risk: str | None = None,
    ) -> tuple[ToolResult, int]:
        if ctx.task.private_integration is not None and refused is not None:
            return refused, 0
        attributes: dict[str, AttributeValue] = {"assistant.tool.name": call.name}
        if risk:
            attributes["assistant.tool.risk"] = risk
        tracer = trace.get_tracer(__name__)
        with tracer.start_as_current_span(
            f"assistant.tool.{call.name}", attributes=attributes
        ) as span:
            if refused is not None:
                span.set_attribute("assistant.tool.refused", True)
                return refused, 0
            started = time.perf_counter()
            result = await self._tools.execute(call, ctx)
            duration_ms = int((time.perf_counter() - started) * 1000)
            span.set_attribute("assistant.tool.duration_ms", duration_ms)
            span.set_attribute("assistant.tool.is_error", result.is_error)
            if result.is_error:
                span.set_status(Status(StatusCode.ERROR, "ToolError"))
            return result, duration_ms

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
