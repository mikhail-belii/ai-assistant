from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from assistant.config import Settings
from assistant.core.agent import Agent
from assistant.core.context import (
    ContextManager,
    LoadSkillTool,
    MemoryContributor,
    SkillsContributor,
)
from assistant.core.contracts import (
    ApprovalHandler,
    ContextContributor,
    EventSink,
    LLMClient,
    MemoryStore,
    SessionStore,
    SkillCatalog,
    ToolProvider,
)
from assistant.core.models import (
    ClientFactory,
    LimitOverrides,
    ModelProfile,
    ModelRegistry,
    SecretBox,
    SqliteProfileStore,
    load_models_file,
    openai_client_factory,
)
from assistant.core.runtime import AgentRuntime
from assistant.core.tools import StaticToolProvider, ToolRegistry
from assistant.harness import (
    ApprovalGate,
    JsonlTracer,
    LocalSandbox,
    PolicySet,
    SqliteSessionStore,
)
from assistant.skills import DirectorySkillCatalog
from assistant.tools_builtin import ListFilesTool, ReadFileTool, RunCommandTool

LEGACY_PROFILE_NAME = "default"


@dataclass
class Plugins:
    tool_providers: list[ToolProvider] = field(default_factory=list[ToolProvider])
    event_sinks: list[EventSink] = field(default_factory=list[EventSink])
    owner_approval: ApprovalHandler | None = None
    autonomous_approval: ApprovalHandler | None = None
    policies: PolicySet | None = None
    session_store: SessionStore | None = None
    llm: LLMClient | None = None
    models: ModelRegistry | None = None
    skill_catalog: SkillCatalog | None = None
    memory_store: MemoryStore | None = None
    context_contributors: list[ContextContributor] = field(default_factory=list[ContextContributor])


def default_system_prompt(workdir: Path) -> str:
    shell = "cmd.exe" if sys.platform == "win32" else "sh"
    return (
        "Ты персональный ИИ-ассистент и разработчик. Ты выполняешь поручения владельца "
        "и работаешь с файлами проекта через инструменты.\n"
        "Правила:\n"
        "- Не выдумывай содержимое файлов и результаты команд: сначала проверь инструментами.\n"
        "- Если действие отклонили, не пытайся выполнить его обходным путём.\n"
        "- Не пытайся читать файлы с секретами (.env, ключи) ни напрямую, ни через команды.\n"
        "- Отвечай по-русски, кратко и по делу.\n"
        f"Окружение: ОС {platform.system()}, оболочка {shell}, папка проекта: {workdir.name}."
    )


async def build_runtime(settings: Settings, plugins: Plugins | None = None) -> AgentRuntime:
    plugins = plugins or Plugins()
    workdir = settings.resolved_workdir()
    data_dir = settings.resolved_data_dir()

    catalog = plugins.skill_catalog
    if catalog is None and settings.resolved_skills_dir().is_dir():
        catalog = DirectorySkillCatalog(settings.resolved_skills_dir())

    providers: list[ToolProvider] = []
    if settings.builtin_tools:
        providers.append(StaticToolProvider([ListFilesTool(), ReadFileTool(), RunCommandTool()]))
    if catalog is not None:
        providers.append(StaticToolProvider([LoadSkillTool(catalog)]))
    providers.extend(plugins.tool_providers)
    tools = await ToolRegistry.from_providers(
        providers,
        timeout_s=settings.tool_timeout_s,
        max_output_chars=settings.tool_max_output_chars,
    )

    models = plugins.models or build_model_registry(settings, plugins.llm)

    agent = Agent(
        tools=tools,
        system_prompt=settings.system_prompt or default_system_prompt(workdir),
        workdir=workdir,
        gate=ApprovalGate(
            policies=plugins.policies,
            owner_handler=plugins.owner_approval,
            autonomous_handler=plugins.autonomous_approval,
        ),
        sandbox=LocalSandbox(workdir, default_timeout_s=settings.command_timeout_s),
        context=build_context(settings, plugins, catalog),
        models=models,
        summarize=settings.context_summarize,
        summary_model=settings.context_summary_model,
    )

    sessions = plugins.session_store or SqliteSessionStore(data_dir / "sessions.db")
    sinks: list[EventSink] = [JsonlTracer(data_dir / "traces"), *plugins.event_sinks]
    return AgentRuntime(agent=agent, sessions=sessions, sinks=sinks, models=models)


def build_model_registry(settings: Settings, llm: LLMClient | None = None) -> ModelRegistry:
    models_file = settings.resolved_models_file()
    file_keys: dict[str, str] = {}
    if models_file.is_file():
        loaded = load_models_file(models_file)
        file_profiles = loaded.profiles
        file_default = loaded.default
    else:
        file_profiles = [legacy_profile(settings)]
        file_default = LEGACY_PROFILE_NAME
        file_keys[LEGACY_PROFILE_NAME] = settings.llm_api_key.get_secret_value()

    secrets = SecretBox(settings.secret_key.get_secret_value()) if settings.secret_key else None
    store = SqliteProfileStore(settings.resolved_data_dir() / "models.db", secrets)

    factory: ClientFactory
    if llm is not None:
        fixed = llm

        def fixed_factory(profile: ModelProfile, api_key: str | None) -> LLMClient:
            return fixed

        factory = fixed_factory
    else:
        factory = openai_client_factory(settings.llm_timeout_s, settings.llm_max_retries)

    return ModelRegistry(
        file_profiles=file_profiles,
        file_default=settings.default_model or file_default,
        store=store,
        client_factory=factory,
        environ=_environment(settings),
        limit_overrides=LimitOverrides(
            compact_after_tokens=settings.context_compact_after_tokens,
            max_tokens=settings.context_max_tokens,
            keep_recent_steps=settings.context_keep_recent_steps,
        ),
        file_keys=file_keys,
    )


def legacy_profile(settings: Settings) -> ModelProfile:
    return ModelProfile(
        name=LEGACY_PROFILE_NAME,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        context_window=settings.llm_context_window,
        temperature=settings.llm_temperature,
        description="Модель из переменных OPENAI_BASE_URL / MODEL в .env",
    )


def build_context(
    settings: Settings, plugins: Plugins, catalog: SkillCatalog | None
) -> ContextManager:
    contributors: list[ContextContributor] = []
    if catalog is not None:
        contributors.append(SkillsContributor(catalog))
    contributors.extend(plugins.context_contributors)
    if plugins.memory_store is not None:
        contributors.append(
            MemoryContributor(plugins.memory_store, limit=settings.memory_recall_limit)
        )
    return ContextManager(contributors)


def _environment(settings: Settings) -> dict[str, str]:
    values: dict[str, str] = {}
    env_file = settings.env_file_path
    if env_file is not None and env_file.is_file():
        values.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
    values.update(os.environ)
    return values
