import asyncio
from pathlib import Path

from assistant.core.agent import INTERRUPTED_TOOL_RESULT, Agent, RunControl, repair_history
from assistant.core.contracts import (
    GenerationSettings,
    LLMResponse,
    Message,
    RunFinished,
    Task,
    ToolCall,
    ToolCallStarted,
)
from assistant.core.tools import ToolRegistry
from assistant.testing import (
    FakeLLMClient,
    ScriptedByTaskLLM,
    SleepTool,
    call,
    reply_text,
    reply_tool_calls,
)


def make_agent(llm: FakeLLMClient | ScriptedByTaskLLM) -> Agent:
    return Agent(
        llm=llm,
        tools=ToolRegistry([SleepTool()]),
        settings=GenerationSettings(model="fake"),
        system_prompt="sys",
        workdir=Path("."),
    )


def test_repair_adds_missing_tool_results() -> None:
    messages = [
        Message.user("x"),
        Message.assistant("", [ToolCall(id="a", name="sleep"), ToolCall(id="b", name="sleep")]),
        Message.tool("a", "готово"),
    ]

    repaired = repair_history(messages)

    assert [(m.role, m.tool_call_id) for m in repaired[-2:]] == [("tool", "a"), ("tool", "b")]
    assert repaired[-1].content == INTERRUPTED_TOOL_RESULT


def test_repair_keeps_complete_history_unchanged() -> None:
    messages = [Message.user("x"), Message.assistant("ответ")]

    assert repair_history(messages) == messages


async def test_cancel_during_slow_tool_stops_quickly_and_repairs_history() -> None:
    llm = FakeLLMClient([reply_tool_calls(call("sleep", "s1", seconds=30)), reply_text("ok")])
    control = RunControl()
    agent = make_agent(llm)

    async def cancel_when_tool_starts() -> RunFinished:
        async for event in agent.run(Task(text="поспи"), control=control):
            if isinstance(event, ToolCallStarted):
                asyncio.get_running_loop().call_later(0.05, control.cancel)
            if isinstance(event, RunFinished):
                return event
        raise AssertionError("нет финального события")

    result = await asyncio.wait_for(cancel_when_tool_starts(), timeout=5)

    assert result.stop_reason == "cancelled"
    assert [m.role for m in result.new_messages] == ["user", "assistant", "tool"]
    assert result.new_messages[-1].content == INTERRUPTED_TOOL_RESULT


async def test_cancel_during_slow_llm_call() -> None:
    llm = ScriptedByTaskLLM({"думай": [reply_text("никогда")]}, delay_s=30)
    control = RunControl()
    asyncio.get_running_loop().call_later(0.05, control.cancel)

    result = await asyncio.wait_for(
        make_agent(llm).run_to_end(Task(text="думай"), control=control), timeout=5
    )

    assert isinstance(result, RunFinished)
    assert result.stop_reason == "cancelled"
    assert [m.role for m in result.new_messages] == ["user"]


async def test_cancel_before_start() -> None:
    control = RunControl()
    control.cancel()
    llm = FakeLLMClient([LLMResponse(message=Message.assistant("x"))])

    result = await make_agent(llm).run_to_end(Task(text="x"), control=control)

    assert isinstance(result, RunFinished)
    assert result.stop_reason == "cancelled"
    assert llm.requests == []
