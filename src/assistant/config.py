from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from assistant.core.tools.mcp_stdio import StdioMcpServer


def _default_config_dir() -> Path:
    """Каталог пользователя для конфигурации и данных ассистента.

    Windows — ``%APPDATA%\\assistant``, прочие ОС — ``~/.assistant``.
    """
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "assistant"
    return Path.home() / ".assistant"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ASSISTANT_",
        extra="ignore",
        populate_by_name=True,
    )

    # Единственный адрес LLM-шлюза: профили моделей и эмбеддингов его не задают.
    gateway_base_url: str = Field(
        default="http://localhost:4000/v1",
        validation_alias=AliasChoices("ASSISTANT_GATEWAY_BASE_URL", "gateway_base_url"),
    )
    llm_api_key: SecretStr = Field(
        default=SecretStr("ollama"),
        validation_alias=AliasChoices(
            "ASSISTANT_LLM_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY", "llm_api_key"
        ),
    )
    llm_model: str = Field(
        default="qwen3:14b",
        validation_alias=AliasChoices("ASSISTANT_LLM_MODEL", "MODEL", "llm_model"),
    )
    llm_temperature: float | None = 0.0
    llm_context_window: int = 16_384
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 2

    models_file: Path = Path("models.toml")
    default_model: str | None = None
    secret_key: SecretStr | None = None
    telegram_bot_token: SecretStr | None = None
    telegram_owner_id: int | None = None
    reminder_timezone: str = "Asia/Tomsk"
    google_calendar_client_id: str | None = None
    google_calendar_client_secret: SecretStr | None = None
    github_token: SecretStr | None = None
    github_repositories: tuple[str, ...] = ()
    github_write_enabled: bool = False
    github_code_write_enabled: bool = False
    github_repository_creation_owner: str | None = None
    github_workflow_write_enabled: bool = False
    espn_enabled: bool = False
    espn_mcp_executable: Path | None = None
    env_file_path: Path | None = None

    workdir: Path = Path(".")
    config_dir: Path = Field(default_factory=_default_config_dir)
    data_dir: Path | None = None
    system_prompt: str | None = None
    ui_color: str | None = None
    prompt_injection_guard: bool = True

    skills_dir: Path = Path("skills")
    memory_enabled: bool = True
    memory_max_items: int = 1000
    memory_collection_name: str = "agent_memory"
    memory_embedders_file: Path = Path("embeddings.toml")
    memory_recall_limit: int = 10
    memory_recall_threshold: float = 0.4
    context_compact_after_tokens: int | None = None
    context_max_tokens: int | None = None
    context_keep_recent_steps: int = 2
    context_summarize: bool = True
    context_summary_model: str | None = None

    tool_timeout_s: float = 300.0
    tool_max_output_chars: int = 20_000
    command_timeout_s: float = 120.0
    sandbox_backend: Literal["local", "docker"] = "local"
    sandbox_image: str = "python:3.12-slim"
    sandbox_docker_user: str = "1000:1000"
    sandbox_docker_memory: str = "512m"
    sandbox_docker_cpus: str = "1.0"
    sandbox_docker_pids_limit: int = 128
    sandbox_docker_network: str = "none"
    builtin_tools: bool = True
    mcp_servers: list[StdioMcpServer] = Field(default_factory=lambda: list[StdioMcpServer]())
    web_call_limit: int = Field(default=2, ge=1, le=12)
    web_profile: Literal["protected", "adult"] = "protected"
    web_allowed_domains: tuple[str, ...] = ()
    web_blocked_domains: tuple[str, ...] = ()
    web_hidden_terms: tuple[str, ...] = ()
    web_brave_api_key: SecretStr | None = None
    web_tavily_api_key: SecretStr | None = None
    marketplace_mpstats_token: SecretStr | None = None

    log_level: str = "WARNING"
    log_format: Literal["json", "text"] = "text"
    log_file: Path | None = None
    tracing_enabled: bool = False
    trace_endpoint: str = Field(
        default="http://localhost:6006",
        validation_alias=AliasChoices(
            "ASSISTANT_TRACE_ENDPOINT", "PHOENIX_COLLECTOR_ENDPOINT", "trace_endpoint"
        ),
    )
    trace_protocol: Literal["http/protobuf", "grpc"] = "http/protobuf"
    tracing_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    trace_capture_content: bool = False
    trace_capture_chars: int = Field(default=2000, ge=1)
    phoenix_project_name: str = Field(
        default="ai-assistant",
        validation_alias=AliasChoices(
            "ASSISTANT_PHOENIX_PROJECT_NAME", "PHOENIX_PROJECT_NAME", "phoenix_project_name"
        ),
    )
    trace_retention_days: int = Field(default=14, ge=1)
    usage_retention_days: int = Field(default=30, ge=1)
    always_trace_owner: bool = True

    @classmethod
    def load(cls, env_file: Path | None = Path(".env"), **overrides: Any) -> Settings:
        create = cast(Callable[..., Settings], cls)
        settings = create(_env_file=env_file, **overrides)
        settings.env_file_path = env_file
        return settings

    @classmethod
    def config_dir_path(cls) -> Path:
        """Каталог пользователя для конфигурации/данных (env или платформенный по умолчанию)."""
        return Path(os.environ.get("ASSISTANT_CONFIG_DIR") or _default_config_dir())

    @classmethod
    def discover_env_file(cls) -> Path | None:
        """Найти ``.env``: сначала рядом с workdir (CWD), затем в каталоге пользователя."""
        for candidate in (Path(".env").resolve(), (cls.config_dir_path() / ".env").resolve()):
            if candidate.is_file():
                return candidate
        return None

    def resolved_workdir(self) -> Path:
        return self.workdir.resolve()

    def resolved_data_dir(self) -> Path:
        if self.data_dir is not None:
            return self._inside_workdir(self.data_dir)
        legacy = self.resolved_workdir() / ".assistant"
        return legacy if legacy.is_dir() else self.config_dir

    def resolved_skills_dir(self) -> Path:
        return self._resolve_config_file(self.skills_dir)

    def resolved_models_file(self) -> Path:
        return self._resolve_config_file(self.models_file)

    def resolved_env_file(self) -> Path:
        """Эффективный путь ``.env``: явный → рядом с workdir → каталог пользователя."""
        if self.env_file_path is not None:
            path = self.env_file_path
            return path if path.is_absolute() else self.resolved_workdir() / path
        local = self.resolved_workdir() / ".env"
        return local if local.is_file() else self.config_dir / ".env"

    def _resolve_config_file(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        local = self.resolved_workdir() / path
        return local if local.exists() else self.config_dir / path

    def _inside_workdir(self, path: Path) -> Path:
        return path if path.is_absolute() else self.resolved_workdir() / path
