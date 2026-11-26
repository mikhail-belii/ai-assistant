from pathlib import Path

from assistant.core.agent import Agent
from assistant.core.contracts import GenerationSettings, LLMResponded, RunFinished, Task, Usage
from assistant.core.tools import ToolRegistry
from assistant.harness import EventBroadcaster, JsonlTracer, read_trace
from assistant.testing import (
    EchoTool,
    FakeLLMClient,
    RecordingEventSink,
    call,
    reply_text,
    reply_tool_calls,
)


async def test_trace_roundtrip(tmp_path: Path) -> None:
    tracer = JsonlTracer(tmp_path / "traces")
    recorder = RecordingEventSink()
    broadcaster = EventBroadcaster([tracer, recorder])
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("echo", text="привет"), usage=Usage(input_tokens=5)),
            reply_text("готово", usage=Usage(output_tokens=2)),
        ]
    )
    agent = Agent(
        llm=llm,
        tools=ToolRegistry([EchoTool()]),
        settings=GenerationSettings(model="fake"),
        system_prompt="sys",
        workdir=tmp_path,
    )
    task = Task(text="скажи привет")

    async for event in agent.run(task):
        await broadcaster.publish(event)

    events = read_trace(tracer.path_for(task.id))
    assert [e.type for e in events] == recorder.types()
    assert recorder.types() == [
        "run_started",
        "llm_responded",
        "tool_call_started",
        "tool_call_finished",
        "llm_responded",
        "run_finished",
    ]
    assert isinstance(events[1], LLMResponded)
    assert events[1].usage.input_tokens == 5
    # Политика конфиденциальности: метаданные остаются, содержимое — нет.
    assert events[1].content == ""
    last = events[-1]
    assert isinstance(last, RunFinished)
    assert last.answer == ""
    assert last.usage.output_tokens == 2
    raw = tracer.path_for(task.id).read_text(encoding="utf-8")
    assert "привет" not in raw
    assert "готово" not in raw
    assert f'"task_id":"{task.id}"' in raw
