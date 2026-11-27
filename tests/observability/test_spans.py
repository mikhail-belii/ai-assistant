import asyncio
from collections.abc import Sequence
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from assistant.core.agent import Agent
from assistant.core.contracts import GenerationSettings, LLMError, Task, Usage
from assistant.core.runtime import AgentRuntime
from assistant.core.tools import ToolRegistry
from assistant.harness import InMemorySessionStore
from assistant.observability import Observability, OtelEventSink
from assistant.testing import EchoTool, FakeLLMClient, call, reply_text, reply_tool_calls


def _named(spans: Sequence[ReadableSpan], name: str) -> list[ReadableSpan]:
    return [span for span in spans if span.name == name]


def _make_agent(llm: FakeLLMClient, workdir: Path) -> Agent:
    return Agent(
        llm=llm,
        tools=ToolRegistry([EchoTool()]),
        settings=GenerationSettings(model="fake"),
        system_prompt="sys",
        workdir=workdir,
    )


async def test_task_span_tree_contains_llm_and_tool_spans(
    observability: Observability,
    span_exporter: InMemorySpanExporter,
    tmp_path: Path,
) -> None:
    span_exporter.clear()
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("echo", text="привет"), usage=Usage(input_tokens=7)),
            reply_text("готово", usage=Usage(output_tokens=3)),
        ]
    )
    runtime = AgentRuntime(
        _make_agent(llm, tmp_path),
        InMemorySessionStore(),
        [OtelEventSink()],
        observability=None,
    )

    async with runtime:
        handle = await runtime.submit(Task(text="скажи привет", interface="telegram"))
        result = await asyncio.wait_for(handle.result(), timeout=5)
        await asyncio.wait_for(runtime.wait_idle(), timeout=5)

    assert result.type == "run_finished"
    observability.force_flush()
    spans = span_exporter.get_finished_spans()
    names = {span.name for span in spans}
    assert {
        "assistant.task",
        "assistant.queue",
        "assistant.run",
        "assistant.context.build",
        "assistant.step",
        "assistant.context.prepare",
        "llm.generate",
        "assistant.tool.echo",
    }.issubset(names)

    roots = _named(spans, "assistant.task")
    runs = _named(spans, "assistant.run")
    steps = _named(spans, "assistant.step")
    tool_spans = _named(spans, "assistant.tool.echo")
    assert len(roots) == 1
    assert len(runs) == 1
    assert len(steps) == 2
    assert len(tool_spans) == 1

    root = roots[0]
    assert root.end_time is not None
    assert root.attributes is not None
    assert root.attributes["assistant.task.id"] == handle.task.id
    assert root.attributes["assistant.interface"] == "telegram"
    run_parent = runs[0].parent
    step_parent = steps[0].parent
    root_context = root.context
    run_context = runs[0].context
    assert run_parent is not None
    assert step_parent is not None
    assert root_context is not None
    assert run_context is not None
    assert run_parent.span_id == root_context.span_id
    assert step_parent.span_id == run_context.span_id

    llm_spans = _named(spans, "llm.generate")
    assert len(llm_spans) == 2
    assert all(span.attributes is not None for span in llm_spans)
    llm_attrs = [span.attributes for span in llm_spans]
    assert any(attrs["gen_ai.usage.input_tokens"] == 7 for attrs in llm_attrs if attrs)
    assert any(attrs["gen_ai.usage.output_tokens"] == 3 for attrs in llm_attrs if attrs)
    assert all(attrs["assistant.call_purpose"] == "agent" for attrs in llm_attrs if attrs)

    tool_attributes = tool_spans[0].attributes
    assert tool_attributes is not None
    assert tool_attributes["assistant.tool.is_error"] is False
    duration = tool_attributes["assistant.tool.duration_ms"]
    assert isinstance(duration, int)
    assert duration >= 0
    assert any(event.name == "assistant.llm_responded" for event in root.events)


async def test_run_failure_marks_root_span_without_leaking_secret(
    observability: Observability,
    span_exporter: InMemorySpanExporter,
    tmp_path: Path,
) -> None:
    span_exporter.clear()
    llm = FakeLLMClient([LLMError("скрытый ключ sk-abcdefgh1234")])
    runtime = AgentRuntime(
        _make_agent(llm, tmp_path),
        InMemorySessionStore(),
        [OtelEventSink()],
        observability=None,
    )

    async with runtime:
        handle = await runtime.submit(Task(text="упадём"))
        result = await asyncio.wait_for(handle.result(), timeout=5)
        await asyncio.wait_for(runtime.wait_idle(), timeout=5)

    assert result.type == "run_failed"
    observability.force_flush()
    spans = span_exporter.get_finished_spans()
    roots = _named(spans, "assistant.task")
    assert len(roots) == 1
    assert roots[0].status.status_code == StatusCode.ERROR
    runs = _named(spans, "assistant.run")
    assert runs and runs[0].status.status_code == StatusCode.ERROR

    failed_events = [event for event in roots[0].events if event.name == "assistant.run_failed"]
    assert failed_events
    attributes = failed_events[0].attributes or {}
    assert "sk-abcdefgh1234" not in str(attributes.get("assistant.run.error", ""))
