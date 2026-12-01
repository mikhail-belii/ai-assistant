"""Проверки команды /config и переключения песочницы через чат."""

import logging
from pathlib import Path

from dotenv import dotenv_values

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.runtime import AgentRuntime
from assistant.harness import DockerSandbox, InMemorySessionStore, LocalSandbox
from assistant.interfaces import ChatState, CommandHandler
from assistant.testing import FakeLLMClient, reply_text


class Prompter:
    def __init__(self) -> None:
        self.said: list[str] = []

    async def say(self, text: str) -> None:
        self.said.append(text)

    async def ask(self, question: str, *, secret: bool = False, default: str | None = None) -> str:
        return default or ""

    @property
    def output(self) -> str:
        return "\n".join(self.said)


async def _setup(tmp_path: Path) -> tuple[Settings, AgentRuntime, CommandHandler]:
    settings = Settings.load(None, workdir=tmp_path, memory_enabled=False)
    runtime = await build_runtime(
        settings,
        Plugins(llm=FakeLLMClient([reply_text("ok")]), session_store=InMemorySessionStore()),
    )
    return settings, runtime, CommandHandler(runtime, settings=settings)


async def test_config_list_shows_editable_settings(tmp_path: Path) -> None:
    _, _, handler = await _setup(tmp_path)
    io = Prompter()

    await handler.handle("/config", ChatState(session_id="s"), io)

    assert "sandbox_backend" in io.output
    assert "log_level" in io.output


async def test_config_set_sandbox_backend_persists_and_applies(tmp_path: Path) -> None:
    settings, runtime, handler = await _setup(tmp_path)
    io = Prompter()

    await handler.handle("/config set sandbox_backend docker", ChatState(session_id="s"), io)

    assert settings.sandbox_backend == "docker"
    assert isinstance(runtime.agent.sandbox, DockerSandbox)
    env = settings.resolved_env_file()
    assert dotenv_values(env)["ASSISTANT_SANDBOX_BACKEND"] == "docker"
    assert "Применено" in io.output


async def test_config_can_switch_back_to_local(tmp_path: Path) -> None:
    settings, runtime, handler = await _setup(tmp_path)
    io = Prompter()

    await handler.handle("/config set sandbox_backend docker", ChatState(session_id="s"), io)
    await handler.handle("/config set sandbox_backend local", ChatState(session_id="s"), io)

    assert settings.sandbox_backend == "local"
    assert isinstance(runtime.agent.sandbox, LocalSandbox)


async def test_config_rejects_invalid_and_unknown(tmp_path: Path) -> None:
    settings, _, handler = await _setup(tmp_path)
    io = Prompter()

    await handler.handle("/config set sandbox_backend vm", ChatState(session_id="s"), io)
    assert settings.sandbox_backend == "local"
    assert "Недопустимое значение" in io.output

    await handler.handle("/config set nope x", ChatState(session_id="s"), io)
    assert "Неизвестный параметр" in io.output


async def test_config_restart_only_setting(tmp_path: Path) -> None:
    settings, _, handler = await _setup(tmp_path)
    io = Prompter()

    await handler.handle("/config set memory_recall_limit 5", ChatState(session_id="s"), io)

    assert settings.memory_recall_limit == 5
    assert "после перезапуска" in io.output


async def test_config_log_level_applies_immediately(tmp_path: Path) -> None:
    _, _, handler = await _setup(tmp_path)
    io = Prompter()
    original = logging.root.level

    try:
        await handler.handle("/config set log_level debug", ChatState(session_id="s"), io)
        assert logging.root.level == logging.DEBUG
    finally:
        logging.root.setLevel(original)


async def test_config_set_ui_color_persists(tmp_path: Path) -> None:
    settings, _, handler = await _setup(tmp_path)
    io = Prompter()

    await handler.handle("/config set ui_color blue", ChatState(session_id="s"), io)

    assert settings.ui_color == "blue"
    assert dotenv_values(settings.resolved_env_file())["ASSISTANT_UI_COLOR"] == "blue"


async def test_sandbox_command_switches_backend(tmp_path: Path) -> None:
    settings, runtime, handler = await _setup(tmp_path)
    io = Prompter()

    await handler.handle("/sandbox docker", ChatState(session_id="s"), io)

    assert settings.sandbox_backend == "docker"
    assert isinstance(runtime.agent.sandbox, DockerSandbox)
