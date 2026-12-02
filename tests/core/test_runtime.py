import asyncio
from pathlib import Path

import pytest

from assistant.core.agent import Agent
from assistant.core.contracts import (
    AgentEvent,
    GenerationSettings,
    LLMError,
    LLMResponse,
    RunFailed,
    RunFinished,
    Task,
)
from assistant.core.runtime import AgentRuntime, RuntimeClosedError
from assistant.core.tools import ToolRegistry
from assistant.harness import InMemorySessionStore
from assistant.testing import (
    EchoTool,
    RecordingEventSink,
    ScriptedByTaskLLM,
    SleepTool,
    call,
    reply_text,
    reply_tool_calls,
)


def make_runtime(
    scripts: dict[str, list[LLMResponse | Exception]],
    delay_s: float = 0.0,
    sessions: InMemorySessionStore | None = None,
) -> tuple[AgentRuntime, RecordingEventSink]:
    agent = Agent(
        llm=ScriptedByTaskLLM(scripts, delay_s=delay_s),
        tools=ToolRegistry([EchoTool(), SleepTool()]),
        settings=GenerationSettings(model="fake"),
        system_prompt="sys",
        workdir=Path("."),
    )
    sink = RecordingEventSink()
    runtime = AgentRuntime(agent, sessions or InMemorySessionStore(), [sink])
    return runtime, sink


def echo_steps(n: int) -> list[LLMResponse | Exception]:
    steps: list[LLMResponse | Exception] = [
        reply_tool_calls(call("echo", f"c{i}", text=str(i))) for i in range(n)
    ]
    steps.append(reply_text("автономная работа завершена"))
    return steps


def index_of(sink: RecordingEventSink, task_id: str, event_type: str) -> int:
    for i, event in enumerate(sink.events):
        if event.task_id == task_id and event.type == event_type:
            return i
    raise AssertionError(f"нет события {event_type} у задачи {task_id}")


async def test_submit_and_get_result() -> None:
    runtime, _ = make_runtime({"привет": [reply_text("здравствуйте")]})

    async with runtime:
        handle = await runtime.submit(Task(text="привет"))
        result = await asyncio.wait_for(handle.result(), timeout=5)

    assert isinstance(result, RunFinished)
    assert result.answer == "здравствуйте"
    assert handle.done


async def test_handle_streams_all_events_in_order() -> None:
    runtime, _ = make_runtime({"эхо": [reply_tool_calls(call("echo", text="1")), reply_text("ok")]})

    async with runtime:
        handle = await runtime.submit(Task(text="эхо"))
        types = [e.type async for e in handle.events()]

    assert types == [
        "task_queued",
        "run_started",
        "llm_responded",
        "tool_call_started",
        "tool_call_finished",
        "llm_responded",
        "run_finished",
    ]


async def test_owner_tasks_run_in_fifo_order() -> None:
    runtime, sink = make_runtime(
        {"первая": [reply_text("1")], "вторая": [reply_text("2")]}, delay_s=0.01
    )

    async with runtime:
        first = await runtime.submit(Task(text="первая"))
        second = await runtime.submit(Task(text="вторая"))
        await asyncio.wait_for(second.result(), timeout=5)

    assert index_of(sink, first.task.id, "run_finished") < index_of(
        sink, second.task.id, "run_started"
    )


async def test_owner_task_preempts_autonomous_and_autonomous_resumes() -> None:
    runtime, sink = make_runtime(
        {"автономная": echo_steps(6), "срочно": [reply_text("сделано")]}, delay_s=0.02
    )

    async with runtime:
        auto = await runtime.submit(Task(text="автономная", source="autonomous"))
        async for event in auto.events():
            if event.type == "tool_call_finished":
                break
        owner = await runtime.submit(Task(text="срочно"))
        owner_result = await asyncio.wait_for(owner.result(), timeout=5)
        auto_result = await asyncio.wait_for(auto.result(), timeout=5)

    assert isinstance(owner_result, RunFinished)
    assert isinstance(auto_result, RunFinished)
    assert auto_result.stop_reason == "completed"
    assert auto_result.answer == "автономная работа завершена"
    paused = index_of(sink, auto.task.id, "task_paused")
    owner_started = index_of(sink, owner.task.id, "run_started")
    owner_finished = index_of(sink, owner.task.id, "run_finished")
    resumed = index_of(sink, auto.task.id, "task_resumed")
    assert paused < owner_started < owner_finished < resumed


async def test_autonomous_does_not_preempt_owner() -> None:
    runtime, sink = make_runtime(
        {"владелец": echo_steps(3), "фон": [reply_text("фон готов")]}, delay_s=0.01
    )

    async with runtime:
        owner = await runtime.submit(Task(text="владелец"))
        auto = await runtime.submit(Task(text="фон", source="autonomous"))
        await asyncio.wait_for(auto.result(), timeout=5)

    assert "task_paused" not in sink.types()
    assert index_of(sink, owner.task.id, "run_finished") < index_of(
        sink, auto.task.id, "run_started"
    )


async def test_cancel_queued_task() -> None:
    runtime, _ = make_runtime(
        {"долгая": [reply_text("x")], "вторая": [reply_text("y")]}, delay_s=0.2
    )

    async with runtime:
        await runtime.submit(Task(text="долгая"))
        second = await runtime.submit(Task(text="вторая"))
        assert second.cancel()
        result = await asyncio.wait_for(second.result(), timeout=5)

    assert isinstance(result, RunFinished)
    assert result.stop_reason == "cancelled"
    assert result.steps == 0


async def test_cancel_running_task() -> None:
    runtime, _ = make_runtime({"спи": [reply_tool_calls(call("sleep", seconds=30))]})

    async with runtime:
        handle = await runtime.submit(Task(text="спи"))
        async for event in handle.events():
            if event.type == "tool_call_started":
                handle.cancel()
        result = await asyncio.wait_for(handle.result(), timeout=5)

    assert isinstance(result, RunFinished)
    assert result.stop_reason == "cancelled"


async def test_cancel_paused_autonomous_task() -> None:
    runtime, _ = make_runtime(
        {"автономная": echo_steps(6), "срочно": [reply_text("ok")]}, delay_s=0.05
    )

    async with runtime:
        auto = await runtime.submit(Task(text="автономная", source="autonomous"))
        async for event in auto.events():
            if event.type == "tool_call_finished":
                break
        owner = await runtime.submit(Task(text="срочно"))
        async for event in auto.events():
            if event.type == "task_paused":
                break
        auto.cancel()
        auto_result = await asyncio.wait_for(auto.result(), timeout=5)
        await asyncio.wait_for(owner.result(), timeout=5)

    assert isinstance(auto_result, RunFinished)
    assert auto_result.stop_reason == "cancelled"


async def test_history_is_saved_and_used_in_next_task() -> None:
    sessions = InMemorySessionStore()
    runtime, _ = make_runtime(
        {
            "меня зовут Миша": [reply_text("Приятно познакомиться")],
            "как меня зовут?": [reply_text("Миша")],
        },
        sessions=sessions,
    )

    async with runtime:
        first = await runtime.submit(Task(text="меня зовут Миша", session_id="chat"))
        await first.result()
        second = await runtime.submit(Task(text="как меня зовут?", session_id="chat"))
        await second.result()

    history = await sessions.load("chat")
    assert [m.content for m in history] == [
        "меня зовут Миша",
        "Приятно познакомиться",
        "как меня зовут?",
        "Миша",
    ]


async def test_failed_task_does_not_stop_runtime() -> None:
    runtime, _ = make_runtime(
        {"сломай": [LLMError("сервер упал")], "дальше": [reply_text("работаю")]}
    )

    async with runtime:
        broken = await runtime.submit(Task(text="сломай"))
        fine = await runtime.submit(Task(text="дальше"))
        broken_result = await broken.result()
        fine_result = await asyncio.wait_for(fine.result(), timeout=5)

    assert isinstance(broken_result, RunFailed)
    assert isinstance(fine_result, RunFinished)


async def test_broken_sink_does_not_break_runtime() -> None:
    class BrokenSink:
        async def handle(self, event: AgentEvent) -> None:
            raise RuntimeError("подписчик сломан")

    runtime, _ = make_runtime({"x": [reply_text("ok")]})
    runtime.add_sink(BrokenSink())

    async with runtime:
        handle = await runtime.submit(Task(text="x"))
        result = await asyncio.wait_for(handle.result(), timeout=5)

    assert isinstance(result, RunFinished)


async def test_is_idle_and_wait_idle() -> None:
    runtime, _ = make_runtime({"x": [reply_text("ok")]}, delay_s=0.05)

    async with runtime:
        assert runtime.is_idle()
        await runtime.submit(Task(text="x"))
        assert not runtime.is_idle()
        await asyncio.wait_for(runtime.wait_idle(), timeout=5)
        assert runtime.is_idle()


async def test_stop_cancels_everything_and_rejects_new_tasks() -> None:
    runtime, _ = make_runtime(
        {"спи": [reply_tool_calls(call("sleep", seconds=30))], "ждёт": [reply_text("x")]}
    )
    await runtime.start()
    running = await runtime.submit(Task(text="спи"))
    waiting = await runtime.submit(Task(text="ждёт"))
    await asyncio.sleep(0.05)

    await asyncio.wait_for(runtime.stop(), timeout=5)

    running_result = await running.result()
    waiting_result = await waiting.result()
    assert isinstance(running_result, RunFinished)
    assert running_result.stop_reason == "cancelled"
    assert isinstance(waiting_result, RunFinished)
    assert waiting_result.stop_reason == "cancelled"
    with pytest.raises(RuntimeClosedError):
        await runtime.submit(Task(text="поздно"))


async def test_stop_runs_registered_callbacks() -> None:
    runtime, _ = make_runtime({})
    called: list[str] = []

    async def close_memory() -> None:
        called.append("memory")

    async def fail() -> None:
        raise RuntimeError("сломалось")

    async def close_last() -> None:
        called.append("last")

    runtime.add_stop_callback(close_memory)
    runtime.add_stop_callback(fail)
    runtime.add_stop_callback(close_last)

    await runtime.start()
    await asyncio.wait_for(runtime.stop(), timeout=5)

    assert called == ["memory", "last"]
