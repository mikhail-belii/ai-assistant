"""Проверки резолва путей конфигурации и данных (config_dir vs workdir)."""

from pathlib import Path

from pytest import MonkeyPatch

from assistant.config import Settings


def test_config_files_prefer_workdir(tmp_path: Path) -> None:
    workdir = tmp_path / "proj"
    workdir.mkdir()
    (workdir / "models.toml").write_text("", encoding="utf-8")
    (workdir / "skills").mkdir()
    config = tmp_path / "cfg"
    config.mkdir()
    (config / "models.toml").write_text("", encoding="utf-8")

    settings = Settings.load(None, workdir=workdir, config_dir=config)

    assert settings.resolved_models_file() == workdir / "models.toml"
    assert settings.resolved_skills_dir() == workdir / "skills"


def test_config_files_fall_back_to_config_dir(tmp_path: Path) -> None:
    workdir = tmp_path / "proj"
    workdir.mkdir()
    config = tmp_path / "cfg"

    settings = Settings.load(None, workdir=workdir, config_dir=config)

    assert settings.resolved_models_file() == config / "models.toml"
    assert settings.resolved_skills_dir() == config / "skills"


def test_data_dir_explicit_wins(tmp_path: Path) -> None:
    settings = Settings.load(None, workdir=tmp_path, data_dir=tmp_path / "data")
    assert settings.resolved_data_dir() == tmp_path / "data"


def test_data_dir_uses_legacy_workdir_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv("ASSISTANT_DATA_DIR", raising=False)
    legacy = tmp_path / ".assistant"
    legacy.mkdir()

    settings = Settings.load(None, workdir=tmp_path, config_dir=tmp_path / "cfg")

    assert settings.resolved_data_dir() == legacy


def test_data_dir_defaults_to_config_dir(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv("ASSISTANT_DATA_DIR", raising=False)

    settings = Settings.load(None, workdir=tmp_path, config_dir=tmp_path / "cfg")

    assert settings.resolved_data_dir() == tmp_path / "cfg"


def test_env_file_explicit(tmp_path: Path) -> None:
    env = tmp_path / "x.env"
    env.write_text("A=1", encoding="utf-8")

    settings = Settings.load(env, workdir=tmp_path)

    assert settings.resolved_env_file() == env


def test_env_file_falls_back_to_config_dir(tmp_path: Path) -> None:
    settings = Settings.load(None, workdir=tmp_path, config_dir=tmp_path / "cfg")

    assert settings.resolved_env_file() == tmp_path / "cfg" / ".env"


def test_discover_env_file_workdir_then_config_dir(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / ".env").write_text("A=1", encoding="utf-8")
    monkeypatch.setenv("ASSISTANT_CONFIG_DIR", str(cfg))
    monkeypatch.chdir(tmp_path)

    assert Settings.discover_env_file() == cfg / ".env"

    (tmp_path / ".env").write_text("B=1", encoding="utf-8")
    assert Settings.discover_env_file() == tmp_path / ".env"
