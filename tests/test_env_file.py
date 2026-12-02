"""Проверки записи настроек в пользовательский .env."""

from pathlib import Path

import pytest
from dotenv import dotenv_values

from assistant.env_file import ConfigWriteError, write_env_values


def test_write_env_values_creates_and_updates(tmp_path: Path) -> None:
    env = tmp_path / ".env"

    write_env_values(env, {"sandbox_backend": "docker"})
    assert dotenv_values(env)["ASSISTANT_SANDBOX_BACKEND"] == "docker"

    write_env_values(env, {"sandbox_backend": "local"})
    assert dotenv_values(env)["ASSISTANT_SANDBOX_BACKEND"] == "local"
    assert env.read_text(encoding="utf-8").count("ASSISTANT_SANDBOX_BACKEND") == 1


def test_write_env_values_keeps_unrelated_lines(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("DEEPSEEK_API_KEY=abc\n", encoding="utf-8")

    write_env_values(env, {"sandbox_backend": "docker"})

    values = dotenv_values(env)
    assert values["DEEPSEEK_API_KEY"] == "abc"
    assert values["ASSISTANT_SANDBOX_BACKEND"] == "docker"


def test_write_env_values_rejects_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASSISTANT_SANDBOX_BACKEND", "local")

    with pytest.raises(ConfigWriteError):
        write_env_values(tmp_path / ".env", {"sandbox_backend": "docker"})
