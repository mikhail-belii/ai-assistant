import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import GenerationSettings, LLMClient, LLMResponse, Message, ToolSpec
from assistant.core.gateway import GatewayPolicy
from assistant.core.models import (
    ModelProfile,
    ModelRegistry,
    ModelRegistryError,
    SecretBox,
    SqliteProfileStore,
    generate_secret_key,
)
from assistant.core.runtime import AgentRuntime
from assistant.harness import DockerSandbox, InMemorySessionStore
from assistant.harness.sandbox_settings import load_image
from assistant.harness.session_index import SessionIndex
from assistant.interfaces import ChatState, CommandHandler
from assistant.interfaces.display import OutputCategory
from assistant.testing import call, reply_text, reply_tool_calls


class ScriptedPrompter:
    def __init__(self, answers: Sequence[str] = ()) -> None:
        self.answers = list(answers)
        self.said: list[str] = []
        self.questions: list[tuple[str, bool]] = []

    async def say(self, text: str) -> None:
        self.said.append(text)

    async def ask(self, question: str, *, secret: bool = False, default: str | None = None) -> str:
        self.questions.append((question, secret))
        return self.answers.pop(0)

    @property
    def output(self) -> str:
        return "\n".join(self.said)


class ToolCallingLLM:
    def __init__(self, can_call_tools: bool = True) -> None:
        self.can_call_tools = can_call_tools

    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], settings: GenerationSettings
    ) -> LLMResponse:
        if any(t.name == "ping" for t in tools):
            return (
                reply_tool_calls(call("ping", text="ok"))
                if self.can_call_tools
                else reply_text("нет")
            )
        return reply_text(f"ответ модели {settings.model}")


def file_profile(name: str) -> ModelProfile:
    return ModelProfile(name=name, base_url="http://localhost:1/v1", model=f"{name}-model")


async def make(
    tmp_path: Path, with_master_key: bool = True, can_call_tools: bool = True
) -> tuple[AgentRuntime, CommandHandler]:
    secrets = SecretBox(generate_secret_key()) if with_master_key else None
    llm = ToolCallingLLM(can_call_tools)
    registry = ModelRegistry(
        [ModelProfile(name="local", base_url="http://localhost:4000/v1", model="qwen3:14b")],
        file_default="local",
        store=SqliteProfileStore(tmp_path / "models.db", secrets),
        client_factory=lambda profile, key: llm,
        environ={"LITELLM_API_KEY": "sk-gateway"},
        gateway=GatewayPolicy("http://localhost:4000/v1"),
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path),
        Plugins(models=registry, session_store=InMemorySessionStore()),
    )
    return runtime, CommandHandler(runtime)


async def make_gateway(tmp_path: Path) -> tuple[AgentRuntime, CommandHandler]:
    llm = ToolCallingLLM()
    registry = ModelRegistry(
        [ModelProfile(name="local", base_url="http://localhost:4000/v1", model="qwen3:14b")],
        file_default="local",
        store=SqliteProfileStore(tmp_path / "models.db", SecretBox(generate_secret_key())),
        client_factory=lambda profile, key: llm,
        environ={"LITELLM_API_KEY": "sk-gateway"},
        gateway=GatewayPolicy("http://localhost:4000/v1"),
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path),
        Plugins(models=registry, session_store=InMemorySessionStore()),
    )
    return runtime, CommandHandler(runtime)


async def make_docker(
    tmp_path: Path, llm: LLMClient | None = None
) -> tuple[AgentRuntime, CommandHandler]:
    secrets = SecretBox(generate_secret_key())
    client = llm or ToolCallingLLM()
    registry = ModelRegistry(
        [file_profile("local")],
        file_default="local",
        store=SqliteProfileStore(tmp_path / "models.db", secrets),
        client_factory=lambda profile, key: client,
        environ={},
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, sandbox_backend="docker"),
        Plugins(models=registry, session_store=InMemorySessionStore()),
    )
    return runtime, CommandHandler(runtime)


@pytest.fixture
def state() -> ChatState:
    return ChatState(session_id="chat")


async def test_help_and_unknown_command(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/help", state, io)
    await commands.handle("/nope", state, io)

    assert "/add_provider" in io.said[0]
    assert "Неизвестная команда /nope" in io.said[1]


async def test_add_provider_happy_path(tmp_path: Path, state: ChatState) -> None:
    runtime, commands = await make(tmp_path)
    io = ScriptedPrompter(["deepseek", "deepseek-flash", "131072", "y"])

    await commands.handle("/add_provider", state, io)

    assert "✓ Модель 'deepseek' добавлена" in io.output
    assert state.model == "deepseek"
    assert not any(secret for _, secret in io.questions)
    info = {i.profile.name: i for i in runtime.models.profiles()}["deepseek"]
    assert info.profile.base_url == "http://localhost:4000/v1"
    assert info.profile.model == "deepseek-flash"
    assert info.profile.api_key_env == "LITELLM_API_KEY"
    assert info.profile.context_window == 131072


async def test_add_provider_in_gateway_mode_uses_alias_and_gateway_key(
    tmp_path: Path, state: ChatState
) -> None:
    runtime, commands = await make_gateway(tmp_path)
    io = ScriptedPrompter(["deepseek", "deepseek-flash", "131072", "y"])

    await commands.handle("/add_provider", state, io)

    assert "✓ Модель 'deepseek' добавлена" in io.output
    assert "через шлюз" in io.output
    assert not any(secret for _, secret in io.questions)
    assert state.model == "deepseek"
    info = {i.profile.name: i for i in runtime.models.profiles()}["deepseek"]
    assert info.profile.base_url == "http://localhost:4000/v1"
    assert info.profile.model == "deepseek-flash"
    assert info.profile.api_key_env == "LITELLM_API_KEY"
    assert info.masked_key == "sk-…eway"


async def test_gateway_mode_rejects_direct_provider(tmp_path: Path, state: ChatState) -> None:
    runtime, _ = await make_gateway(tmp_path)

    with pytest.raises(ModelRegistryError, match="шлюз"):
        await runtime.models.add(
            ModelProfile(
                name="direct", base_url="https://api.deepseek.com", model="deepseek-flash"
            ),
            None,
            validate=False,
        )


async def test_add_provider_reasks_invalid_answers(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter(["Bad Name", "local", "ok-name", "deepseek-flash", "abc", "", "n"])

    await commands.handle("/add_provider", state, io)

    assert "строчные латинские" in io.output
    assert "уже занято" in io.output
    assert "целое число" in io.output
    assert "✓ Модель 'ok-name' добавлена" in io.output
    assert state.model is None


async def test_add_provider_rejects_model_without_tools(tmp_path: Path, state: ChatState) -> None:
    runtime, commands = await make(tmp_path, can_call_tools=False)
    io = ScriptedPrompter(["weak", "tiny", ""])

    await commands.handle("/add_provider", state, io)

    assert "✗ Модель не добавлена" in io.output
    assert "weak" not in runtime.models.names()


async def test_add_provider_needs_gateway(tmp_path: Path, state: ChatState) -> None:
    secrets = SecretBox(generate_secret_key())
    registry = ModelRegistry(
        [file_profile("local")],
        file_default="local",
        store=SqliteProfileStore(tmp_path / "models.db", secrets),
        client_factory=lambda profile, key: ToolCallingLLM(),
        environ={},
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path),
        Plugins(models=registry, session_store=InMemorySessionStore()),
    )
    commands = CommandHandler(runtime)
    io = ScriptedPrompter()

    await commands.handle("/add_provider", state, io)

    assert "LLM-шлюз не настроен" in io.output


async def test_add_provider_can_be_cancelled(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter(["отмена"])

    await commands.handle("/add_provider", state, io)

    assert io.said[-1] == "Отменено."


async def test_models_model_default_remove(tmp_path: Path, state: ChatState) -> None:
    runtime, commands = await make(tmp_path)
    await runtime.models.add(
        ModelProfile(name="extra", base_url="http://localhost:4000/v1", model="em"),
        None,
        validate=False,
    )
    io = ScriptedPrompter(["y"])

    await commands.handle("/model extra", state, io)
    await commands.handle("/models", state, io)
    await commands.handle("/model missing", state, io)
    await commands.handle("/default extra", state, io)
    await commands.handle("/remove_provider extra", state, io)
    await commands.handle("/remove_provider local", state, ScriptedPrompter(["y"]))

    assert state.model is None
    assert "→  extra" in io.said[1] or "→* extra" in io.said[1]
    assert "Ошибка: Модель 'missing' не найдена" in io.output
    assert "Модель 'extra' удалена" in io.output
    assert runtime.models.default_name == "local"


async def test_chat_model_is_used_for_tasks(tmp_path: Path, state: ChatState) -> None:
    from assistant.core.contracts import RunFinished, Task

    runtime, commands = await make(tmp_path)
    await runtime.models.add(
        ModelProfile(name="other", base_url="http://localhost:4000/v1", model="other-model"),
        None,
    )
    await commands.handle("/model other", state, ScriptedPrompter())

    async with runtime:
        handle = await runtime.submit(
            Task(text="привет", session_id=state.session_id, model=state.model)
        )
        result = await handle.result()

    assert isinstance(result, RunFinished)
    assert result.answer == "ответ модели other-model"


async def test_check_and_new(tmp_path: Path, state: ChatState) -> None:
    runtime, commands = await make(tmp_path)
    await runtime.sessions.append("chat", [Message.user("старое")])
    io = ScriptedPrompter()

    await commands.handle("/check", state, io)
    await commands.handle("/new", state, io)

    assert "✓" in io.output
    assert await runtime.sessions.load("chat") == []


async def test_new_starts_new_chat_and_keeps_old(tmp_path: Path, state: ChatState) -> None:
    runtime, _ = await make(tmp_path)
    data_dir = tmp_path / "data"
    settings = Settings.load(None, workdir=tmp_path, data_dir=data_dir)
    index = SessionIndex(data_dir / "sessions_index.json")
    old = index.new_session(str(tmp_path), title="Старый чат")
    state.session_id = old
    await runtime.sessions.append(old, [Message.user("старое сообщение")])
    commands = CommandHandler(runtime, settings=settings, session_index=index, workdir=tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/new", state, io)

    assert state.session_id != old
    assert state.session_changed
    assert state.model is None
    assert [entry.id for entry in index.entries(str(tmp_path))] == [state.session_id, old]
    assert [message.content for message in await runtime.sessions.load(old)] == ["старое сообщение"]

    await commands.handle("/clear", state, io)

    assert await runtime.sessions.load(state.session_id) == []
    assert [message.content for message in await runtime.sessions.load(old)] == ["старое сообщение"]


async def test_chats_lists_and_switches_session(tmp_path: Path, state: ChatState) -> None:
    runtime, _ = await make(tmp_path)
    data_dir = tmp_path / "data"
    settings = Settings.load(None, workdir=tmp_path, data_dir=data_dir)
    index = SessionIndex(data_dir / "sessions_index.json")
    first = index.new_session(str(tmp_path), title="Первый чат")
    second = index.new_session(str(tmp_path), title="Второй чат")
    index.set_model(second, str(tmp_path), "local")
    commands = CommandHandler(runtime, settings=settings, session_index=index, workdir=tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/chats", state, io)

    assert "Первый чат" in io.output
    assert "Второй чат" in io.output
    assert first in io.output and second in io.output

    await commands.handle("/chats 1", state, io)

    assert state.session_id == second
    assert state.model == "local"
    assert state.session_changed
    assert "Открыт чат" in io.output

    # Переключение не меняет порядок списка: номера остаются стабильными.
    assert [entry.id for entry in index.entries(str(tmp_path))] == [second, first]

    await commands.handle(f"/chats {first}", state, io)

    assert state.session_id == first
    assert state.model is None


async def test_chats_reports_unknown_chat(tmp_path: Path, state: ChatState) -> None:
    runtime, _ = await make(tmp_path)
    data_dir = tmp_path / "data"
    settings = Settings.load(None, workdir=tmp_path, data_dir=data_dir)
    index = SessionIndex(data_dir / "sessions_index.json")
    index.new_session(str(tmp_path), title="Единственный")
    commands = CommandHandler(runtime, settings=settings, session_index=index, workdir=tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/chats 99", state, io)

    assert "не найден" in io.output


async def test_chats_requires_session_catalog(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/chats", state, io)

    assert "недоступен" in io.output


async def test_logs_show_current_level(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/logs", state, io)

    assert "Текущий уровень логирования:" in io.output


async def test_logs_set_level(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/logs debug", state, io)
    assert "Уровень логирования изменён на debug" in io.output

    await commands.handle("/logs", state, io)
    assert "debug" in io.output.lower()

    await commands.handle("/logs warning", state, io)
    assert "Уровень логирования изменён на warning" in io.output


async def test_logs_invalid_level(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/logs foobar", state, io)

    assert "Неизвестный уровень 'foobar" in io.output
    assert "debug" in io.output


async def test_show_lists_categories_and_changes_visibility(
    tmp_path: Path, state: ChatState
) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/show", state, io)
    assert "tools" in io.output
    assert "on " in io.output

    await commands.handle("/show tools off", state, io)
    assert not state.outputs.enabled(OutputCategory.TOOLS)

    await commands.handle("/show tools", state, io)
    assert state.outputs.enabled(OutputCategory.TOOLS)

    await commands.handle("/show prompt on", state, io)
    assert state.outputs.enabled(OutputCategory.PROMPT)


async def test_show_all_off_and_on(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/show all off", state, io)
    assert not any(state.outputs.enabled(category) for category in OutputCategory)

    await commands.handle("/show all on", state, io)
    assert all(state.outputs.enabled(category) for category in OutputCategory)


async def test_show_rejects_unknown_category_and_value(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/show unknown", state, io)
    assert "Неизвестная категория 'unknown'" in io.output

    await commands.handle("/show tools maybe", state, io)
    assert "Некорректное значение 'maybe'" in io.output


async def test_sandbox_shows_local(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/sandbox", state, io)

    assert "local" in io.output


async def test_sandbox_set_image(tmp_path: Path, state: ChatState) -> None:
    runtime, commands = await make_docker(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/sandbox python:3.10-slim", state, io)

    assert "python:3.10-slim" in io.output
    sandbox = runtime.agent.sandbox
    assert isinstance(sandbox, DockerSandbox)
    assert sandbox.image == "python:3.10-slim"


async def test_sandbox_check_local_image(
    tmp_path: Path, state: ChatState, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, commands = await make_docker(tmp_path)

    class _Inspect:
        async def wait(self) -> int:
            return 0

    async def fake_exec(*args: object, **kwargs: object) -> _Inspect:
        return _Inspect()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    io = ScriptedPrompter()

    await commands.handle("/sandbox check python:3.12-slim", state, io)

    assert "есть локально" in io.output


class _ImageLLM:
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        settings: GenerationSettings,
    ) -> LLMResponse:
        return reply_text("python:3.11-slim")


async def test_sandbox_suggest_sets_image(tmp_path: Path, state: ChatState) -> None:
    runtime, commands = await make_docker(tmp_path, _ImageLLM())
    io = ScriptedPrompter()

    await commands.handle("/sandbox suggest", state, io)

    assert "python:3.11-slim" in io.output
    sandbox = runtime.agent.sandbox
    assert isinstance(sandbox, DockerSandbox)
    assert sandbox.image == "python:3.11-slim"


async def test_sandbox_set_image_persists(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make_docker(tmp_path)
    io = ScriptedPrompter()

    await commands.handle("/sandbox node:22", state, io)

    assert load_image(tmp_path / ".assistant" / "sandbox.json") == "node:22"


async def test_sandbox_persisted_image_loaded_on_build(tmp_path: Path, state: ChatState) -> None:
    _, commands = await make_docker(tmp_path)
    await commands.handle("/sandbox node:22", state, ScriptedPrompter())

    runtime2, _ = await make_docker(tmp_path)
    sandbox = runtime2.agent.sandbox

    assert isinstance(sandbox, DockerSandbox)
    assert sandbox.image == "node:22"
