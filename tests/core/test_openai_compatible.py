from types import SimpleNamespace
from typing import Any, cast

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from assistant.core.contracts import GenerationSettings, Message, ToolCall
from assistant.core.llm.openai_compatible import (
    OpenAICompatibleClient,
    from_openai_completion,
    parse_arguments,
    to_openai_message,
)
from assistant.observability.context import bind_task_context


def completion(message: dict[str, Any], usage: dict[str, Any] | None = None) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "qwen3:14b",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": usage,
        }
    )


def test_parses_text_answer_with_usage() -> None:
    response = from_openai_completion(
        completion(
            {"role": "assistant", "content": "Привет"},
            {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        )
    )

    assert response.message.content == "Привет"
    assert response.message.tool_calls == []
    assert response.usage.input_tokens == 12
    assert response.usage.output_tokens == 3
    assert response.model == "qwen3:14b"


def test_parses_tool_calls_and_reasoning() -> None:
    response = from_openai_completion(
        completion(
            {
                "role": "assistant",
                "content": "",
                "reasoning": "Нужно прочитать файл",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                    }
                ],
            }
        )
    )

    assert response.reasoning == "Нужно прочитать файл"
    assert response.message.tool_calls == [
        ToolCall(id="call_1", name="read_file", arguments={"path": "a.txt"})
    ]


def test_broken_arguments_are_kept_as_invalid() -> None:
    assert parse_arguments('{"path": ') == ({}, '{"path": ')
    assert parse_arguments("[1, 2]") == ({}, "[1, 2]")
    assert parse_arguments("") == ({}, None)


def test_assistant_message_with_tool_calls_is_serialized() -> None:
    message = Message.assistant(
        "", [ToolCall(id="call_1", name="read_file", arguments={"path": "файл.txt"})]
    )

    result = dict(to_openai_message(message))

    assert result["role"] == "assistant"
    assert result["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "файл.txt"}'},
        }
    ]


def test_tool_message_is_serialized() -> None:
    result = dict(to_openai_message(Message.tool("call_1", "содержимое")))

    assert result == {"role": "tool", "content": "содержимое", "tool_call_id": "call_1"}


async def test_chat_request_carries_task_metadata() -> None:
    response = completion({"role": "assistant", "content": "Привет"})
    recorded: dict[str, object] = {}

    async def create(**kwargs: object) -> ChatCompletion:
        recorded.update(kwargs)
        return response

    stub = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)), max_retries=2
    )
    client = OpenAICompatibleClient(
        base_url="http://localhost:4000/v1",
        api_key="sk-gateway",
        client=cast(AsyncOpenAI, stub),
    )

    with bind_task_context(
        task_id="task-1", session_id="session-1", source="owner", interface="cli"
    ):
        await client.complete([Message.user("привет")], [], GenerationSettings(model="qwen3:14b"))

    assert recorded["extra_body"] == {
        "metadata": {
            "task_id": "task-1",
            "session_id": "session-1",
            "source": "owner",
            "interface": "cli",
            "call_purpose": "agent",
        }
    }
