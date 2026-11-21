from collections.abc import Sequence
from pathlib import Path

from assistant.core.agent import Agent
from assistant.core.context import (
    SUMMARY_HEADING,
    ContextLimits,
    ContextManager,
    LLMSummarizer,
    SummaryResult,
    SummaryState,
    TokenCounter,
    render_transcript,
    summary_cut,
)
from assistant.core.contracts import (
    ContextCompacted,
    GenerationSettings,
    LLMResponse,
    Message,
    RunFinished,
    Task,
    ToolCall,
    ToolSpec,
    Usage,
)
from assistant.core.tools import ToolRegistry
from assistant.testing import EchoTool, call, reply_text, reply_tool_calls

BIG = "x" * 3000


def step(call_id: str, content: str = BIG) -> list[Message]:
    return [
        Message.assistant("", [ToolCall(id=call_id, name="echo", arguments={"text": "?"})]),
        Message.tool(call_id, content),
    ]


class RecordingSummarizer:
    def __init__(self, texts: Sequence[str | Exception] = ("сводка",)) -> None:
        self.texts = list(texts)
        self.calls: list[tuple[str, list[Message]]] = []

    async def summarize(self, previous: str, messages: Sequence[Message]) -> SummaryResult:
        self.calls.append((previous, list(messages)))
        item = self.texts.pop(0) if self.texts else "сводка"
        if isinstance(item, Exception):
            raise item
        return SummaryResult(text=item, usage=Usage(input_tokens=100, output_tokens=20))


def test_counter_starts_neutral_and_learns_per_model() -> None:
    counter = TokenCounter()
    messages = [Message.user("а" * 300)]
    raw = counter.raw(messages)

    counter.calibrate("qwen", raw, raw * 2)

    assert counter.factor("other") == 1.0
    assert counter.estimate(messages, "qwen") == raw * 2
    assert counter.samples("qwen") == 1


def test_counter_weights_large_samples_and_clamps() -> None:
    counter = TokenCounter()
    counter.calibrate("m", 100, 500)
    counter.calibrate("m", 10_000, 12_000)

    assert 1.15 < counter.factor("m") < 1.3

    counter.calibrate("wild", 10, 10_000)
    assert counter.factor("wild") == 4.0
    counter.calibrate("ignored", 0, 100)
    assert counter.factor("ignored") == 1.0


def test_summary_cut_keeps_recent_steps_and_never_splits_tool_pairs() -> None:
    history = [Message.user("старое"), Message.assistant("ответ")]
    messages = [
        Message.system("s"),
        *history,
        Message.user("задача"),
        *step("a"),
        *step("b"),
        *step("c"),
    ]
    history_end = 3

    assert summary_cut(messages, history_end, keep_recent_steps=2) == 6
    assert messages[6].tool_calls[0].id == "b"
    assert summary_cut(messages, history_end, keep_recent_steps=5) == history_end


async def test_history_is_replaced_by_summary_in_system_prompt() -> None:
    summarizer = RecordingSummarizer(["- владельца зовут Миша"])
    manager = ContextManager(limits=ContextLimits(compact_after_tokens=500))
    history = [Message.user("меня зовут Миша"), Message.assistant(BIG)]
    messages = [Message.system("база"), *history, Message.user("как меня зовут?")]
    state = SummaryState()

    prepared = await manager.prepare(messages, 3, state=state, summarizer=summarizer)

    assert prepared.method == "summary"
    assert prepared.summarized_messages == 2
    assert [m.content for m in summarizer.calls[0][1]] == ["меня зовут Миша", BIG]
    assert [m.role for m in prepared.messages] == ["system", "user"]
    assert SUMMARY_HEADING in prepared.messages[0].content
    assert "владельца зовут Миша" in prepared.messages[0].content
    assert prepared.messages[1].content == "как меня зовут?"
    assert prepared.tokens_after < prepared.tokens_before
    assert prepared.summary_usage.total_tokens == 120
    assert state.covered == 3


async def test_run_steps_are_summarized_but_task_and_recent_steps_stay() -> None:
    summarizer = RecordingSummarizer()
    manager = ContextManager(limits=ContextLimits(compact_after_tokens=1500, keep_recent_steps=2))
    messages = [Message.system("s"), Message.user("задача"), *step("a"), *step("b"), *step("c")]

    prepared = await manager.prepare(messages, 1, state=SummaryState(), summarizer=summarizer)

    summarized = summarizer.calls[0][1]
    assert summarized[0].content == "задача"
    assert [m.tool_call_id for m in summarized if m.role == "tool"] == ["a"]
    assert [(m.role, m.tool_call_id) for m in prepared.messages[1:]] == [
        ("user", None),
        ("assistant", None),
        ("tool", "b"),
        ("assistant", None),
        ("tool", "c"),
    ]
    assert prepared.messages[1].content == "задача"


async def test_summary_is_rolling_and_not_repeated_without_need() -> None:
    summarizer = RecordingSummarizer(["первая", "вторая"])
    manager = ContextManager(limits=ContextLimits(compact_after_tokens=1500, keep_recent_steps=1))
    state = SummaryState()
    messages = [Message.system("s"), Message.user("задача"), *step("a"), *step("b")]

    await manager.prepare(messages, 1, state=state, summarizer=summarizer)
    small = await manager.prepare(messages, 1, state=state, summarizer=summarizer)
    messages += step("c")
    await manager.prepare(messages, 1, state=state, summarizer=summarizer)

    assert not small.changed
    assert len(summarizer.calls) == 2
    previous, new_part = summarizer.calls[1]
    assert previous == "первая"
    assert [m.tool_call_id for m in new_part if m.role == "tool"] == ["b"]
    assert state.text == "вторая"


async def test_failed_or_empty_summary_falls_back_to_truncation() -> None:
    for answer in (RuntimeError("модель недоступна"), ""):
        manager = ContextManager(
            limits=ContextLimits(compact_after_tokens=500, keep_recent_steps=1)
        )
        messages = [Message.system("s"), Message.user("задача"), *step("a"), *step("b")]
        state = SummaryState()

        prepared = await manager.prepare(
            messages, 1, state=state, summarizer=RecordingSummarizer([answer])
        )

        assert prepared.method == "truncate"
        assert prepared.compacted_results == 1
        assert not state.active


async def test_session_summary_is_reused_until_history_changes() -> None:
    manager = ContextManager()
    history = [Message.user("раз"), Message.assistant("два")]
    messages = [Message.system("s"), *history, Message.user("три"), Message.assistant("четыре")]
    manager.remember("chat", SummaryState(text="сводка", covered=3), messages)

    reused = manager.initial_state(
        "chat", [*history, Message.user("три"), Message.assistant("четыре")]
    )
    other = manager.initial_state("chat", [Message.user("совсем другое")])
    manager.forget("chat")
    forgotten = manager.initial_state("chat", history)

    assert (reused.text, reused.covered) == ("сводка", 3)
    assert not other.active
    assert not forgotten.active


async def test_llm_summarizer_renders_transcript() -> None:
    class CapturingLLM:
        def __init__(self) -> None:
            self.request: list[Message] = []

        async def complete(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSpec],
            settings: GenerationSettings,
        ) -> LLMResponse:
            self.request = list(messages)
            return reply_text("  итог  ", usage=Usage(input_tokens=50, output_tokens=5))

    llm = CapturingLLM()
    summarizer = LLMSummarizer(llm, GenerationSettings(model="m"), max_result_chars=10)

    result = await summarizer.summarize(
        "старая сводка", [Message.user("задача"), *step("a", "0123456789ABCDEF")]
    )

    assert result.text == "итог"
    assert result.usage.total_tokens == 55
    prompt = llm.request[1].content
    assert "Предыдущая сводка:\nстарая сводка" in prompt
    assert "Агент вызвал echo" in prompt
    assert "Результат echo: 0123456789… [ещё 6 символов]" in prompt
    assert render_transcript([Message.system("скрыто")]) == ""


class ScriptedLLM:
    def __init__(self, replies: Sequence[LLMResponse]) -> None:
        self.replies = list(replies)
        self.requests: list[list[Message]] = []

    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], settings: GenerationSettings
    ) -> LLMResponse:
        self.requests.append(list(messages))
        if not tools:
            return reply_text("- сводка шагов", usage=Usage(input_tokens=400, output_tokens=40))
        return self.replies.pop(0)


async def test_agent_summarizes_counts_usage_and_calibrates() -> None:
    usage = Usage(input_tokens=1000, output_tokens=10)
    llm = ScriptedLLM(
        [
            reply_tool_calls(call("echo", "a", text=BIG), usage=usage),
            reply_tool_calls(call("echo", "b", text=BIG), usage=usage),
            reply_tool_calls(call("echo", "c", text=BIG), usage=usage),
            reply_text("готово", usage=usage),
        ]
    )
    context = ContextManager(limits=ContextLimits(compact_after_tokens=1500, keep_recent_steps=1))
    agent = Agent(
        llm=llm,
        tools=ToolRegistry([EchoTool()]),
        settings=GenerationSettings(model="m"),
        system_prompt="база",
        context=context,
    )

    events = [e async for e in agent.run(Task(text="эхо", session_id="s1"))]

    compactions = [e for e in events if isinstance(e, ContextCompacted)]
    assert compactions
    assert compactions[0].method == "summary"
    assert compactions[0].usage.total_tokens == 440
    finished = events[-1]
    assert isinstance(finished, RunFinished)
    assert finished.answer == "готово"
    summary_calls = len(compactions)
    assert finished.usage.input_tokens == 4 * 1000 + summary_calls * 400
    assert all(m.content == BIG for m in finished.new_messages if m.role == "tool")
    assert context.counter.samples("m") == 4
    last_request = llm.requests[-1]
    assert SUMMARY_HEADING in last_request[0].content
    assert context.initial_state("s1", finished.new_messages).active


async def test_summarization_can_be_disabled() -> None:
    llm = ScriptedLLM(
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
        settings=GenerationSettings(model="m"),
        context=ContextManager(
            limits=ContextLimits(compact_after_tokens=1500, keep_recent_steps=1)
        ),
        summarize=False,
        workdir=Path("."),
    )

    events = [e async for e in agent.run(Task(text="эхо"))]

    methods = {e.method for e in events if isinstance(e, ContextCompacted)}
    assert methods == {"truncate"}
