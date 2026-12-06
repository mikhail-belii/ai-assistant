from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from types import TracebackType
from typing import TYPE_CHECKING

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from opentelemetry.util.types import AttributeValue

from assistant.calendar_privacy import (
    calendar_intent,
    explicit_calendar_question,
    without_calendar_turns,
)
from assistant.core.agent import Agent, RunControl
from assistant.core.contracts import (
    AgentEvent,
    ApprovalRequested,
    ApprovalResolved,
    EventSink,
    FinalEvent,
    Message,
    RunFailed,
    RunFinished,
    SessionStore,
    Task,
    TaskPaused,
    TaskQueued,
    TaskResumed,
    Usage,
)
from assistant.core.contracts.tasks import PrivateIntegration
from assistant.core.models import ModelRegistry, ModelRegistryError, ResolvedModel
from assistant.github import explicit_github_question, github_intent, github_mcp_requested
from assistant.integration_privacy import IntegrationModel, PrivateHistory
from assistant.observability.context import bind_task_context

if TYPE_CHECKING:
    from assistant.liquipedia import LiquipediaClient
    from assistant.observability import Observability
    from assistant.reminders import ReminderService
    from assistant.tools_builtin.calendar import CalendarConnection

logger = logging.getLogger(__name__)


class RuntimeClosedError(RuntimeError):
    pass


class TaskHandle:
    def __init__(self, task: Task, runtime: AgentRuntime) -> None:
        self.task = task
        self._runtime = runtime
        self._events: asyncio.Queue[AgentEvent] = asyncio.Queue()
        self._final: asyncio.Future[FinalEvent] = asyncio.get_running_loop().create_future()

    @property
    def done(self) -> bool:
        return self._final.done()

    async def events(self) -> AsyncIterator[AgentEvent]:
        while True:
            event = await self._events.get()
            yield event
            if isinstance(event, RunFinished | RunFailed):
                return

    async def result(self) -> FinalEvent:
        return await asyncio.shield(self._final)

    def cancel(self) -> bool:
        return self._runtime.cancel(self.task.id)

    def deliver(self, event: AgentEvent) -> None:
        self._events.put_nowait(event)
        if isinstance(event, RunFinished | RunFailed) and not self._final.done():
            self._final.set_result(event)


@dataclass
class _Job:
    task: Task
    handle: TaskHandle
    control: RunControl = field(default_factory=RunControl)
    run: AsyncGenerator[AgentEvent] | None = None
    queued_at_ns: int = field(default_factory=time.time_ns)
    queued_position: int = 0
    integration_model: IntegrationModel | None = None
    awaiting_approval: bool = False


class AgentRuntime:
    def __init__(
        self,
        agent: Agent,
        sessions: SessionStore,
        sinks: Iterable[EventSink] = (),
        models: ModelRegistry | None = None,
        observability: Observability | None = None,
        reminders: ReminderService | None = None,
        calendar: CalendarConnection | None = None,
        liquipedia: LiquipediaClient | None = None,
    ) -> None:
        self._agent = agent
        self._models = models
        self._observability = observability
        self._reminders = reminders
        self.calendar = calendar
        self._liquipedia = liquipedia
        self._private_history: dict[tuple[str, PrivateIntegration], PrivateHistory] = {}
        self._sessions = sessions
        self._sinks = list(sinks)
        self._stop_callbacks: list[Callable[[], Awaitable[None]]] = []
        self._owner_queue: deque[_Job] = deque()
        self._autonomous_queue: deque[_Job] = deque()
        self._paused: deque[_Job] = deque()
        self._active: dict[str, _Job] = {}
        self._wake = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._worker: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task[None]] = set()
        self._closing = False

    @property
    def _tracer(self) -> trace.Tracer:
        if self._observability is not None:
            return self._observability.tracer
        return trace.get_tracer("assistant.runtime")

    @property
    def agent(self) -> Agent:
        return self._agent

    @property
    def sessions(self) -> SessionStore:
        return self._sessions

    async def load_history(self, session_id: str) -> list[Message]:
        return without_calendar_turns(await self._sessions.load(session_id))

    def forget_private_history(
        self, *, session_id: str | None = None, integration: PrivateIntegration | None = None
    ) -> None:
        for key in tuple(self._private_history):
            session, scope = key
            if (session_id is None or session == session_id) and (
                integration is None or scope == integration
            ):
                del self._private_history[key]

    def _recent_private(
        self, session_id: str, integration: PrivateIntegration
    ) -> PrivateHistory | None:
        key = (session_id, integration)
        recent = self._private_history.get(key)
        if recent is not None and recent.expired:
            del self._private_history[key]
            return None
        return recent

    @property
    def models(self) -> ModelRegistry:
        if self._models is None:
            raise RuntimeError("Рантайм создан без реестра моделей")
        return self._models

    def add_sink(self, sink: EventSink) -> None:
        self._sinks.append(sink)

    def add_stop_callback(self, callback: Callable[[], Awaitable[None]]) -> None:
        """Регистрирует освобождение ресурса при остановке рантайма."""
        self._stop_callbacks.append(callback)

    async def start(self) -> None:
        if self._worker is None:
            self._closing = False
            self._worker = asyncio.create_task(self._work(), name="agent-runtime")
            if self._reminders is not None:
                self._reminders.start()

    async def stop(self, timeout_s: float = 10.0) -> None:
        self._closing = True
        for job in [*self._owner_queue, *self._autonomous_queue]:
            await self._finish_unstarted(job)
        self._owner_queue.clear()
        self._autonomous_queue.clear()
        for job in [*self._paused, *self._active.values()]:
            job.control.cancel()
        self._wake.set()
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=timeout_s)
        except TimeoutError:
            logger.warning("Рантайм не успел корректно завершить задачи за %s с", timeout_s)
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
            self._worker = None
        if self._reminders is not None:
            await self._reminders.stop()
        if self._liquipedia is not None:
            await self._liquipedia.close()
        for callback in self._stop_callbacks:
            try:
                await callback()
            except Exception:
                logger.exception("Не удалось освободить ресурс при остановке рантайма")
        self.forget_private_history()
        if self._observability is not None:
            self._observability.shutdown()

    async def __aenter__(self) -> AgentRuntime:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()

    async def submit(self, task: Task) -> TaskHandle:
        if self._closing:
            raise RuntimeClosedError("Рантайм остановлен и не принимает задачи")
        explicit_calendar = explicit_calendar_question(task.text)
        explicit_github = explicit_github_question(task.text)
        if explicit_calendar is not None:
            task = task.model_copy(
                update={
                    "text": explicit_calendar,
                    "private_calendar": True,
                    "private_github": False,
                }
            )
        elif explicit_github is not None:
            task = task.model_copy(
                update={"text": explicit_github, "private_github": True, "private_calendar": False}
            )
        elif (
            task.private_integration is None
            and task.source == "owner"
            and (
                github_mcp_requested(task.text.strip())
                or github_intent(
                    task.text.strip(),
                    repository_creation_enabled=(
                        self._agent.tools.get("github_create_repository") is not None
                    ),
                    followup=self._recent_private(task.session_id, "github") is not None,
                )
            )
        ):
            task = task.model_copy(update={"private_github": True})
        elif (
            self.calendar is not None
            and task.source == "owner"
            and task.private_integration is None
            and calendar_intent(
                task.text.strip(),
                followup=self._recent_private(task.session_id, "calendar") is not None,
            )
        ):
            task = task.model_copy(update={"private_calendar": True})
        job = _Job(task=task, handle=TaskHandle(task, self))
        queue = self._owner_queue if task.source == "owner" else self._autonomous_queue
        queue.append(job)
        self._idle.clear()
        job.queued_position = self._position(job)
        with bind_task_context(
            task_id=task.id,
            session_id=task.session_id,
            source=task.source,
            interface=task.interface,
            private=task.private_integration is not None,
        ):
            await self._emit(
                job,
                TaskQueued(task_id=task.id, source=task.source, position=job.queued_position),
            )
        self._wake.set()
        return job.handle

    def cancel(self, task_id: str) -> bool:
        for queue in (self._owner_queue, self._autonomous_queue):
            for job in queue:
                if job.task.id == task_id:
                    queue.remove(job)
                    job.control.cancel()
                    self._finish_unstarted_nowait(job)
                    return True
        for job in [*self._paused, *self._active.values()]:
            if job.task.id == task_id:
                job.control.cancel()
                self._wake.set()
                return True
        return False

    def is_idle(self) -> bool:
        return (
            not self._active
            and not self._owner_queue
            and not self._autonomous_queue
            and not self._paused
        )

    @property
    def owner_tasks_waiting(self) -> int:
        return len(self._owner_queue)

    async def wait_idle(self) -> None:
        await self._idle.wait()

    def _position(self, job: _Job) -> int:
        if job.task.source == "owner":
            return len(self._owner_queue)
        return len(self._owner_queue) + len(self._paused) + len(self._autonomous_queue)

    def _next_job(self) -> _Job | None:
        if self._active:
            if all(
                job.task.source == "owner" and job.task.interface == "cli" and job.awaiting_approval
                for job in self._active.values()
            ):
                for queued in self._owner_queue:
                    if queued.task.interface == "telegram":
                        self._owner_queue.remove(queued)
                        return queued
            return None
        for job in self._paused:
            if job.control.is_cancelled:
                self._paused.remove(job)
                return job
        if self._owner_queue:
            return self._owner_queue.popleft()
        if self._paused:
            return self._paused.popleft()
        if self._autonomous_queue:
            return self._autonomous_queue.popleft()
        return None

    async def _work(self) -> None:
        async with asyncio.TaskGroup() as group:
            while True:
                self._wake.clear()
                job = self._next_job()
                if job is None:
                    if self.is_idle():
                        self._idle.set()
                    await self._wake.wait()
                    continue
                self._idle.clear()
                self._active[job.task.id] = job
                group.create_task(self._execute_job(job))

    async def _execute_job(self, job: _Job) -> None:
        try:
            await self._drive(job)
        except Exception:
            logger.exception("Сбой рантайма при выполнении задачи %s", job.task.id)
            await self._fail(job, "Внутренняя ошибка рантайма")
        finally:
            self._active.pop(job.task.id)
            self._wake.set()

    async def _drive(self, job: _Job) -> None:
        task = job.task
        attributes: dict[str, AttributeValue] = {
            "assistant.task.id": task.id,
            "assistant.session.id": task.session_id,
            "assistant.task.source": task.source,
            "assistant.interface": task.interface,
        }
        with bind_task_context(
            task_id=task.id,
            session_id=task.session_id,
            source=task.source,
            interface=task.interface,
            private=task.private_integration is not None,
        ):
            with self._tracer.start_as_current_span(
                "assistant.task",
                attributes=attributes,
                start_time=job.queued_at_ns,
                record_exception=False,
            ) as span:
                queue_span = self._tracer.start_span(
                    "assistant.queue",
                    start_time=job.queued_at_ns,
                    attributes={"assistant.queue.position": job.queued_position},
                )
                queue_span.end()
                try:
                    await self._run_job(job, span)
                except Exception as exc:
                    if task.private_integration is None:
                        span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                    raise

    async def _run_job(self, job: _Job, span: trace.Span) -> None:
        run = job.run
        integration = job.task.private_integration
        if run is None:
            model: ResolvedModel | None = None
            history: list[Message] = []
            if integration is None:
                history = await self.load_history(job.task.session_id)
            elif job.task.source == "owner" and self._models is not None:
                try:
                    model = self._models.resolve(job.task.model)
                except ModelRegistryError:
                    pass  # Agent.run reports the model selection error.
                if model is not None:
                    job.integration_model = (model.name, model.base_url, model.settings.model)
                    recent = self._recent_private(job.task.session_id, integration)
                    if recent is not None and recent.model == job.integration_model:
                        history = recent.messages()
            run = job.run = self._agent.run(job.task, history, job.control, resolved_model=model)
        else:
            span.add_event("assistant.task.resumed")
            await self._emit(job, TaskResumed(task_id=job.task.id))

        while True:
            if self._should_yield_to_owner(job):
                self._paused.append(job)
                span.add_event("assistant.task.paused")
                await self._emit(
                    job,
                    TaskPaused(task_id=job.task.id, reason="поступило поручение владельца"),
                )
                return
            try:
                event = await anext(run)
            except StopAsyncIteration:
                await self._fail(job, "Агент завершился без финального события")
                return
            except Exception as e:
                if integration is not None:
                    logger.warning("Сбой приватной задачи %s (%s)", job.task.id, type(e).__name__)
                    await self._fail(job, "Не удалось обработать приватную задачу.")
                else:
                    logger.exception("Агент упал при выполнении задачи %s", job.task.id)
                    await self._fail(job, f"{type(e).__name__}: {e}")
                return

            if isinstance(event, RunFinished | RunFailed):
                self._record_final(span, event)
                await self._save_history(job, event)
                await self._emit(job, event)
                await run.aclose()
                return
            await self._emit(job, event)

    def _should_yield_to_owner(self, job: _Job) -> bool:
        return (
            job.task.source == "autonomous"
            and bool(self._owner_queue)
            and not job.control.is_cancelled
        )

    async def _save_history(self, job: _Job, event: FinalEvent) -> None:
        if not event.new_messages:
            return
        integration = job.task.private_integration
        if integration is not None:
            if job.integration_model is not None and isinstance(event, RunFinished):
                session_id = job.task.session_id
                recent = self._recent_private(session_id, integration)
                if recent is None or recent.model != job.integration_model:
                    recent = self._private_history[(session_id, integration)] = PrivateHistory(
                        job.integration_model
                    )
                recent.append(event.new_messages)
            return
        try:
            await self._sessions.append(job.task.session_id, event.new_messages)
        except Exception:
            logger.exception("Не удалось сохранить историю задачи %s", job.task.id)

    async def _emit(self, job: _Job, event: AgentEvent) -> None:
        if isinstance(event, ApprovalRequested | ApprovalResolved):
            job.awaiting_approval = isinstance(event, ApprovalRequested)
            self._wake.set()
        job.handle.deliver(event)
        if job.task.private_integration is not None:
            return
        for sink in self._sinks:
            try:
                await sink.handle(event)
            except Exception:
                logger.exception("Подписчик %s упал на событии %s", type(sink).__name__, event.type)

    @staticmethod
    def _record_final(span: trace.Span, event: FinalEvent) -> None:
        if not span.is_recording():
            return
        if isinstance(event, RunFinished):
            span.set_attribute("assistant.run.stop_reason", event.stop_reason)
        span.set_attribute("assistant.run.steps", event.steps)
        span.set_attribute("assistant.run.usage.input_tokens", event.usage.input_tokens)
        span.set_attribute("assistant.run.usage.output_tokens", event.usage.output_tokens)
        span.set_attribute("assistant.run.usage.cached_tokens", event.usage.cached_tokens)
        if isinstance(event, RunFailed):
            span.set_status(Status(StatusCode.ERROR, "RunFailed"))

    async def _fail(self, job: _Job, error: str) -> None:
        if job.run is not None:
            await job.run.aclose()
        await self._emit(job, RunFailed(task_id=job.task.id, error=error, steps=0, usage=Usage()))

    async def _finish_unstarted(self, job: _Job) -> None:
        await self._emit(job, _cancelled_before_start(job.task))

    def _finish_unstarted_nowait(self, job: _Job) -> None:
        background = asyncio.get_running_loop().create_task(self._finish_unstarted(job))
        self._background.add(background)
        background.add_done_callback(self._background.discard)


def _cancelled_before_start(task: Task) -> RunFinished:
    return RunFinished(
        task_id=task.id,
        answer="",
        stop_reason="cancelled",
        steps=0,
        usage=Usage(),
        new_messages=[],
    )
