from pathlib import Path

from assistant.core.agent import Agent
from assistant.core.context import (
    COMPACTED_MARKER,
    ContextLimits,
    ContextManager,
    MemoryContributor,
    MemoryPolicyContributor,
    StaticSection,
    estimate_tokens,
)
from assistant.core.contracts import (
    ContextCompacted,
    GenerationSettings,
    MemoryItem,
    Message,
    RunFinished,
    RunStarted,
    Task,
    ToolCall,
)
from assistant.core.tools import ToolRegistry
from assistant.testing import (
    EchoTool,
    FakeLLMClient,
    InMemoryMemoryStore,
    call,
    reply_text,
    reply_tool_calls,
)

BIG = "x" * 3000


def tool_round(call_id: str, content: str = BIG) -> list[Message]:
    return [
        Message.assistant("", [ToolCall(id=call_id, name="echo", arguments={"text": "?"})]),
        Message.tool(call_id, content),
    ]


class BrokenSection:
    async def contribute(self, task: Task) -> str | None:
        raise RuntimeError("сломался")


class EmptySection:
    async def contribute(self, task: Task) -> str | None:
        return None


def test_estimate_grows_with_content() -> None:
    small = estimate_tokens([Message.user("привет")])
    large = estimate_tokens([Message.user("привет" * 100)])

    assert 0 < small < large


async def test_system_prompt_is_assembled_in_order_and_skips_broken_parts() -> None:
    manager = ContextManager(
        [StaticSection("## Первый"), BrokenSection(), EmptySection(), StaticSection("## Второй")]
    )

    prompt = await manager.build_system_prompt("База", Task(text="x"))

    assert prompt == "База\n\n## Первый\n\n## Второй"


async def test_memory_policy_is_present_without_saved_items() -> None:
    manager = ContextManager([MemoryPolicyContributor()])

    prompt = await manager.build_system_prompt("База", Task(text="x"))

    assert "## Долговременная память" in prompt
    assert "remember" in prompt
    assert "preference" in prompt
    assert "error" in prompt
    assert "без просьбы" in prompt
    assert "Пример:" not in prompt
    assert len(prompt) < 1200


async def test_recalled_memory_is_built_separately_from_system_prompt() -> None:
    store = InMemoryMemoryStore(
        [MemoryItem(text="Владелец просит отвечать коротко", tags=["стиль"])]
    )
    manager = ContextManager(
        [MemoryPolicyContributor(), StaticSection("## Не память")],
        memory_contributors=[MemoryContributor(store)],
    )
    task = Task(text="как отвечать")

    prompt = await manager.build_system_prompt("База", task)
    memory = await manager.build_memory_context(task)

    assert "## Долговременная память" in prompt
    assert "## Что ты помнишь" not in prompt
    assert "отвечать коротко" not in prompt
    assert "## Что ты помнишь" in memory
    assert "Сведения из долговременной памяти" not in memory
    assert "score=" not in memory
    assert "отвечать коротко" in memory


async def test_broken_memory_contributor_does_not_break_prompt() -> None:
    manager = ContextManager(memory_contributors=[BrokenSection()])

    prompt = await manager.build_system_prompt("База", Task(text="x"))
    memory = await manager.build_memory_context(Task(text="x"))

    assert prompt == "База"
    assert memory == ""


async def test_small_context_is_untouched() -> None:
    manager = ContextManager(limits=ContextLimits(compact_after_tokens=10_000, max_tokens=20_000))
    messages = [Message.system("s"), Message.user("u"), *tool_round("a", "короткий результат")]

    prepared = await manager.prepare(messages, history_end=1)

    assert not prepared.changed
    assert prepared.messages == messages


async def test_old_tool_results_are_compacted_recent_are_kept() -> None:
    manager = ContextManager(limits=ContextLimits(compact_after_tokens=100, keep_recent_steps=2))
    messages = [
        Message.system("s"),
        Message.user("u"),
        *tool_round("a"),
        *tool_round("b"),
        *tool_round("c"),
    ]

    prepared = await manager.prepare(messages, history_end=1)

    by_id = {m.tool_call_id: m.content for m in prepared.messages if m.role == "tool"}
    assert COMPACTED_MARKER in by_id["a"]
    assert "3000 символов" in by_id["a"]
    assert by_id["b"] == BIG
    assert by_id["c"] == BIG
    assert prepared.compacted_results == 1
    assert prepared.tokens_after < prepared.tokens_before
    assert messages[3].content == BIG


async def test_compaction_keeps_message_structure() -> None:
    manager = ContextManager(limits=ContextLimits(compact_after_tokens=100, keep_recent_steps=1))
    messages = [Message.system("s"), Message.user("u"), *tool_round("a"), *tool_round("b")]

    prepared = await manager.prepare(messages, history_end=1)

    assert [(m.role, m.tool_call_id) for m in prepared.messages] == [
        (m.role, m.tool_call_id) for m in messages
    ]


async def test_oldest_history_turns_are_dropped_at_turn_boundaries() -> None:
    manager = ContextManager(limits=ContextLimits(max_tokens=500))
    history = [
        Message.user("ход 1"),
        *tool_round("a"),
        Message.assistant("ответ 1"),
        Message.user("ход 2"),
        *tool_round("b"),
        Message.assistant("ответ 2"),
        Message.user("ход 3"),
        Message.assistant("ответ 3"),
    ]
    messages = [Message.system("s"), *history, Message.user("текущий вопрос")]

    prepared = await manager.prepare(messages, history_end=1 + len(history))

    contents = [m.content for m in prepared.messages]
    assert contents[0] == "s"
    assert contents[1] == "ход 3"
    assert contents[-1] == "текущий вопрос"
    assert prepared.dropped_messages == 8
    assert prepared.messages[1].role == "user"


async def test_current_run_is_never_dropped() -> None:
    manager = ContextManager(limits=ContextLimits(max_tokens=10))
    messages = [
        Message.system("s"),
        Message.user("старое"),
        Message.assistant("старый ответ"),
        Message.user("текущее"),
        *tool_round("a"),
    ]

    prepared = await manager.prepare(messages, history_end=3)

    assert [m.content for m in prepared.messages[:2]] == ["s", "текущее"]
    assert prepared.messages[-1].content == BIG


async def test_agent_sends_compacted_view_but_keeps_full_history() -> None:
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("echo", "a", text=BIG)),
            reply_tool_calls(call("echo", "b", text=BIG)),
            reply_tool_calls(call("echo", "c", text=BIG)),
            reply_text("готово"),
        ]
    )
    agent = Agent(
        llm=llm,
        tools=ToolRegistry([EchoTool()]),
        settings=GenerationSettings(model="fake"),
        system_prompt="База",
        workdir=Path("."),
        context=ContextManager(
            [StaticSection("## Доп. раздел")],
            ContextLimits(compact_after_tokens=1000, keep_recent_steps=2),
        ),
        summarize=False,
    )

    events = [e async for e in agent.run(Task(text="эхо"))]

    started = events[0]
    assert isinstance(started, RunStarted)
    assert started.system_prompt == "База\n\n## Доп. раздел"
    assert llm.requests[0].messages[0].content == "База\n\n## Доп. раздел"
    compactions = [e for e in events if isinstance(e, ContextCompacted)]
    assert compactions
    assert compactions[-1].step == 4
    last_request_tools = [m.content for m in llm.requests[3].messages if m.role == "tool"]
    assert COMPACTED_MARKER in last_request_tools[0]
    assert last_request_tools[1:] == [BIG, BIG]
    finished = events[-1]
    assert isinstance(finished, RunFinished)
    assert all(m.content == BIG for m in finished.new_messages if m.role == "tool")
