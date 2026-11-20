from pathlib import Path

from assistant.core.agent import Agent
from assistant.core.contracts import (
    AgentEvent,
    ApprovalRequested,
    ApprovalResolved,
    Decision,
    GenerationSettings,
    RiskLevel,
    Task,
    ToolCallFinished,
)
from assistant.core.tools import ToolRegistry
from assistant.harness import ApprovalGate, AutoApprove, Policy, PolicySet
from assistant.testing import (
    DangerousEchoTool,
    EchoTool,
    FakeLLMClient,
    ScriptedApprovalHandler,
    call,
    reply_text,
    reply_tool_calls,
)


def make_agent(llm: FakeLLMClient, gate: ApprovalGate, *tools: EchoTool) -> Agent:
    return Agent(
        llm=llm,
        tools=ToolRegistry(tools),
        settings=GenerationSettings(model="fake"),
        system_prompt="sys",
        workdir=Path("."),
        gate=gate,
    )


async def run(agent: Agent, task: Task) -> list[AgentEvent]:
    return [e async for e in agent.run(task)]


def finished(events: list[AgentEvent]) -> list[ToolCallFinished]:
    return [e for e in events if isinstance(e, ToolCallFinished)]


async def test_safe_tool_runs_without_asking() -> None:
    handler = ScriptedApprovalHandler([])
    llm = FakeLLMClient([reply_tool_calls(call("echo", text="hi")), reply_text("ok")])

    events = await run(
        make_agent(llm, ApprovalGate(owner_handler=handler), EchoTool()), Task(text="x")
    )

    assert handler.requests == []
    assert not any(isinstance(e, ApprovalRequested) for e in events)
    assert finished(events)[0].result.content == "hi"


async def test_dangerous_tool_runs_after_approval() -> None:
    tool = DangerousEchoTool()
    handler = ScriptedApprovalHandler([Decision.approve()])
    llm = FakeLLMClient([reply_tool_calls(call("dangerous_echo", text="rm")), reply_text("ok")])

    events = await run(make_agent(llm, ApprovalGate(owner_handler=handler), tool), Task(text="x"))

    assert handler.requests[0].risk == RiskLevel.DANGEROUS
    assert [a.text for a in tool.calls] == ["rm"]
    types = [e.type for e in events]
    assert types.index("approval_requested") < types.index("approval_resolved")
    assert types.index("approval_resolved") < types.index("tool_call_finished")


async def test_denied_tool_is_not_executed_and_model_is_told() -> None:
    tool = DangerousEchoTool()
    handler = ScriptedApprovalHandler([Decision.deny("слишком рискованно")])
    llm = FakeLLMClient([reply_tool_calls(call("dangerous_echo", text="rm")), reply_text("ok")])

    events = await run(make_agent(llm, ApprovalGate(owner_handler=handler), tool), Task(text="x"))

    assert tool.calls == []
    result = finished(events)[0].result
    assert result.is_error
    assert "отклонил" in result.content
    assert "слишком рискованно" in result.content
    tool_message = llm.requests[1].messages[-1]
    assert tool_message.role == "tool"
    assert "отклонил" in tool_message.content


async def test_default_gate_denies_dangerous_tools() -> None:
    tool = DangerousEchoTool()
    llm = FakeLLMClient([reply_tool_calls(call("dangerous_echo", text="rm")), reply_text("ok")])

    await run(make_agent(llm, ApprovalGate(), tool), Task(text="x"))

    assert tool.calls == []


async def test_autonomous_tasks_use_their_own_handler() -> None:
    owner = ScriptedApprovalHandler([])
    gate = ApprovalGate(owner_handler=owner)
    tool = DangerousEchoTool()
    llm = FakeLLMClient([reply_tool_calls(call("dangerous_echo", text="rm")), reply_text("ok")])

    events = await run(make_agent(llm, gate, tool), Task(text="x", source="autonomous"))

    assert owner.requests == []
    assert tool.calls == []
    resolved = [e for e in events if isinstance(e, ApprovalResolved)]
    assert "автономном" in resolved[0].reason


async def test_policy_can_forbid_tool_entirely() -> None:
    policies = PolicySet(autonomous=Policy(denied_tools=frozenset({"echo"})))
    gate = ApprovalGate(policies=policies, autonomous_handler=AutoApprove())
    echo = EchoTool()
    llm = FakeLLMClient([reply_tool_calls(call("echo", text="x")), reply_text("ok")])

    events = await run(make_agent(llm, gate, echo), Task(text="x", source="autonomous"))

    assert echo.calls == []
    resolved = [e for e in events if isinstance(e, ApprovalResolved)]
    assert resolved[0].decided_by == "policy"
    assert "запрещён" in finished(events)[0].result.content


async def test_mixed_calls_in_one_step() -> None:
    echo, danger = EchoTool(), DangerousEchoTool()
    handler = ScriptedApprovalHandler([Decision.deny()])
    llm = FakeLLMClient(
        [
            reply_tool_calls(
                call("echo", "a", text="safe"), call("dangerous_echo", "b", text="risky")
            ),
            reply_text("ok"),
        ]
    )

    events = await run(
        make_agent(llm, ApprovalGate(owner_handler=handler), echo, danger), Task(text="x")
    )

    results = {e.call.id: e.result for e in finished(events)}
    assert results["a"].content == "safe"
    assert results["b"].is_error
    assert danger.calls == []
