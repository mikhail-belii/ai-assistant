import asyncio
from pathlib import Path

import pytest

from assistant.app import Plugins, build_runtime
from assistant.app.bootstrap import build_model_registry
from assistant.config import Settings
from assistant.core.contracts import MemoryItem, RunFinished, Task
from assistant.core.models.embedders import load_embedders_file
from assistant.core.tools import StaticToolProvider
from assistant.harness import InMemorySessionStore, read_trace
from assistant.testing import (
    EchoTool,
    FakeLLMClient,
    InMemoryMemoryStore,
    call,
    reply_text,
    reply_tool_calls,
)


def make_settings(tmp_path: Path) -> Settings:
    return Settings.load(None, workdir=tmp_path)


async def test_build_runtime_runs_task_and_writes_trace(tmp_path: Path) -> None:
    llm = FakeLLMClient([reply_tool_calls(call("echo", text="плагин")), reply_text("готово")])
    plugins = Plugins(
        tool_providers=[StaticToolProvider([EchoTool()])],
        session_store=InMemorySessionStore(),
        llm=llm,
        # Без embedder-профиля bootstrap не создаёт Chroma-память, поэтому
        # подставляем in-memory реализацию, чтобы проверить набор инструментов.
        memory_store=InMemoryMemoryStore(),
    )

    runtime = await build_runtime(make_settings(tmp_path), plugins)
    async with runtime:
        handle = await runtime.submit(Task(text="проверка"))
        result = await asyncio.wait_for(handle.result(), timeout=5)

    assert isinstance(result, RunFinished)
    assert result.answer == "готово"
    tool_names = [t.name for t in llm.requests[0].tools]
    expected = [
        "list_files",
        "read_file",
        "run_command",
        "web_search",
        "web_read",
        "marketplace_search",
        "remember",
        "forget",
        "clear_all",
        "echo",
    ]
    assert tool_names == expected
    trace = read_trace(tmp_path / ".assistant" / "traces" / f"{handle.task.id}.jsonl")
    assert trace[-1].type == "run_finished"


async def test_builtin_tools_can_be_disabled(tmp_path: Path) -> None:
    settings = Settings.load(None, workdir=tmp_path, builtin_tools=False)
    llm = FakeLLMClient([reply_text("ok")])

    runtime = await build_runtime(settings, Plugins(llm=llm, session_store=InMemorySessionStore()))
    async with runtime:
        await (await runtime.submit(Task(text="x"))).result()

    assert llm.requests[0].tools == []


async def test_system_prompt_mentions_environment(tmp_path: Path) -> None:
    llm = FakeLLMClient([reply_text("ok")])

    runtime = await build_runtime(
        make_settings(tmp_path), Plugins(llm=llm, session_store=InMemorySessionStore())
    )
    async with runtime:
        await (await runtime.submit(Task(text="x"))).result()

    system = llm.requests[0].messages[0].content
    assert "ОС" in system
    assert "секретами" in system


def test_settings_accept_existing_env_names(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "ASSISTANT_GATEWAY_BASE_URL=http://localhost:5000/v1\n"
        "OPENAI_API_KEY=sk-secret\n"
        "MODEL=deepseek-flash\n"
        "ASSISTANT_COMMAND_TIMEOUT_S=30\n",
        encoding="utf-8",
    )

    settings = Settings.load(env)

    assert settings.gateway_base_url == "http://localhost:5000/v1"
    assert settings.llm_model == "deepseek-flash"
    assert settings.llm_api_key.get_secret_value() == "sk-secret"
    assert "sk-secret" not in repr(settings)
    assert settings.command_timeout_s == 30


def test_default_settings_point_to_llm_gateway(tmp_path: Path) -> None:
    settings = Settings.load(None, workdir=tmp_path)

    assert settings.gateway_base_url == "http://localhost:4000/v1"


def test_gateway_api_key_env_is_accepted(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("LITELLM_API_KEY=sk-gateway\n", encoding="utf-8")

    settings = Settings.load(env)

    assert settings.llm_api_key.get_secret_value() == "sk-gateway"


async def test_embedding_api_key_is_read_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("LITELLM_API_KEY=sk-gateway\n", encoding="utf-8")
    # Файлы конфигурации резолвятся от models.toml: без него embeddings.toml
    # ищется в каталоге пользователя, а не в workdir.
    (tmp_path / "models.toml").write_text(
        'default = "local"\n\n'
        "[models.local]\n"
        'model = "qwen3:14b"\n'
        'api_key_env = "LITELLM_API_KEY"\n',
        encoding="utf-8",
    )
    (tmp_path / "embeddings.toml").write_text(
        'default = "gateway"\n\n'
        "[embedders.gateway]\n"
        'model = "bge-m3"\n'
        'api_key_env = "LITELLM_API_KEY"\n',
        encoding="utf-8",
    )
    embedder_kwargs: dict[str, object] = {}

    class FakeEmbedder:
        def __init__(self, **kwargs: object) -> None:
            embedder_kwargs.update(kwargs)

        @property
        def signature(self) -> str:
            return "fake"

    class FakeMemoryStore:
        def __init__(self, **kwargs: object) -> None:
            pass

    monkeypatch.setattr("assistant.memory.embedder.OpenAICompatibleEmbedder", FakeEmbedder)
    monkeypatch.setattr("assistant.memory.ChromaMemoryStore", FakeMemoryStore)

    runtime = await build_runtime(
        Settings.load(env, workdir=tmp_path),
        Plugins(llm=FakeLLMClient([reply_text("ok")]), session_store=InMemorySessionStore()),
    )
    async with runtime:
        pass

    assert embedder_kwargs["api_key"] == "sk-gateway"
    assert embedder_kwargs["base_url"] == "http://localhost:4000"


def test_registry_enforces_gateway_by_default(tmp_path: Path) -> None:
    settings = Settings.load(None, workdir=tmp_path)

    registry = build_model_registry(settings)

    assert registry.gateway is not None
    assert registry.gateway.base_url == "http://localhost:4000/v1"


def test_gateway_env_drives_profile_base_url(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "ASSISTANT_GATEWAY_BASE_URL=http://localhost:5000/v1\n",
        encoding="utf-8",
    )

    registry = build_model_registry(Settings.load(env, workdir=tmp_path))

    profiles = registry.profiles()
    assert profiles
    assert all(p.profile.base_url == "http://localhost:5000/v1" for p in profiles)


def test_repository_embedding_profiles_rely_on_gateway_env() -> None:
    path = Path(__file__).resolve().parents[2] / "embeddings.toml"

    profiles = load_embedders_file(path).profiles

    assert profiles
    assert all(p.base_url == "" for p in profiles)


async def test_skills_folder_is_picked_up_automatically(tmp_path: Path) -> None:
    skill = tmp_path / "skills" / "run-tests"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: run-tests\ndescription: Как запускать тесты\n---\nТекст", encoding="utf-8"
    )
    llm = FakeLLMClient([reply_text("ok")])

    runtime = await build_runtime(
        make_settings(tmp_path), Plugins(llm=llm, session_store=InMemorySessionStore())
    )
    async with runtime:
        await (await runtime.submit(Task(text="x"))).result()

    assert "load_skill" in [t.name for t in llm.requests[0].tools]
    assert "- run-tests: Как запускать тесты" in llm.requests[0].messages[0].content


async def test_memory_plugin_adds_memory_section(tmp_path: Path) -> None:
    memory = InMemoryMemoryStore([MemoryItem(text="Владелец любит краткие ответы")])
    llm = FakeLLMClient([reply_text("ok")])

    runtime = await build_runtime(
        make_settings(tmp_path),
        Plugins(llm=llm, session_store=InMemorySessionStore(), memory_store=memory),
    )
    async with runtime:
        await (await runtime.submit(Task(text="Какие ответы любит владелец?"))).result()

    messages = llm.requests[0].messages
    system = messages[0].content
    assert "## Долговременная память" in system
    assert "проактивно" in system or "без просьбы" in system
    assert "## Что ты помнишь" not in system
    assert [message.role for message in messages] == ["system", "system", "user"]
    assert "## Что ты помнишь" in messages[1].content
    assert "краткие ответы" in messages[1].content
    assert "load_skill" not in [t.name for t in llm.requests[0].tools]


async def test_summary_model_setting_routes_summaries_to_cheap_model(tmp_path: Path) -> None:
    from collections.abc import Sequence

    from assistant.core.contracts import (
        ContextCompacted,
        GenerationSettings,
        LLMClient,
        LLMResponse,
        Message,
        ToolSpec,
        Usage,
    )
    from assistant.core.models import ModelProfile, ModelRegistry

    big = "y" * 6000
    calls: list[str] = []

    class Client:
        def __init__(self, name: str, replies: list[LLMResponse]) -> None:
            self.name = name
            self.replies = replies

        async def complete(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSpec],
            settings: GenerationSettings,
        ) -> LLMResponse:
            calls.append(f"{self.name}:{'tools' if tools else 'summary'}")
            if not tools:
                return reply_text("- сводка", usage=Usage(input_tokens=1))
            return self.replies.pop(0)

    main = Client(
        "main",
        [
            reply_tool_calls(call("echo", "a", text=big)),
            reply_tool_calls(call("echo", "b", text=big)),
            reply_text("ок"),
        ],
    )
    cheap = Client("cheap", [])
    clients: dict[str, LLMClient] = {"main": main, "cheap": cheap}
    registry = ModelRegistry(
        [
            ModelProfile(name="main", base_url="http://m/v1", model="big", context_window=4096),
            ModelProfile(name="cheap", base_url="http://c/v1", model="small"),
        ],
        file_default="main",
        client_factory=lambda profile, key: clients[profile.name],
        environ={},
    )
    settings = Settings.load(
        None, workdir=tmp_path, context_summary_model="cheap", context_keep_recent_steps=1
    )

    runtime = await build_runtime(
        settings,
        Plugins(
            models=registry,
            tool_providers=[StaticToolProvider([EchoTool()])],
            session_store=InMemorySessionStore(),
        ),
    )
    async with runtime:
        handle = await runtime.submit(Task(text="эхо"))
        events = [e async for e in handle.events()]

    assert any(isinstance(e, ContextCompacted) and e.method == "summary" for e in events)
    assert "cheap:summary" in calls
    assert "main:summary" not in calls
