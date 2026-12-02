"""Проверки первого запуска: заполнение каталога пользователя стандартной конфигурацией."""

from pathlib import Path

from assistant.first_run import ensure_user_config

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = ROOT / "src" / "assistant" / "defaults"


def test_ensure_user_config_seeds_defaults(tmp_path: Path) -> None:
    ensure_user_config(tmp_path)

    assert (tmp_path / "models.toml").is_file()
    assert (tmp_path / "embeddings.toml").is_file()
    assert (tmp_path / "skills" / "run-tests" / "SKILL.md").is_file()
    env = (tmp_path / ".env").read_text(encoding="utf-8")
    assert "ASSISTANT_SECRET_KEY=" in env
    assert "DEEPSEEK_API_KEY=" in env


def test_ensure_user_config_does_not_overwrite_existing_files(tmp_path: Path) -> None:
    ensure_user_config(tmp_path)

    models = tmp_path / "models.toml"
    models.write_text("# мой конфиг\n", encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text("ASSISTANT_SECRET_KEY=custom\n", encoding="utf-8")

    ensure_user_config(tmp_path)

    assert models.read_text(encoding="utf-8") == "# мой конфиг\n"
    assert env.read_text(encoding="utf-8") == "ASSISTANT_SECRET_KEY=custom\n"


def test_defaults_match_repo_config(tmp_path: Path) -> None:
    # Страховка от рассинхронизации: поставляемые defaults повторяют корневые файлы.
    assert (DEFAULTS / "models.toml").read_text(encoding="utf-8") == (
        ROOT / "models.toml"
    ).read_text(encoding="utf-8")
    assert (DEFAULTS / "embeddings.toml").read_text(encoding="utf-8") == (
        ROOT / "embeddings.toml"
    ).read_text(encoding="utf-8")
    for skill in (ROOT / "skills").glob("*/SKILL.md"):
        relative = skill.relative_to(ROOT / "skills")
        assert (DEFAULTS / "skills" / relative).read_text(encoding="utf-8") == skill.read_text(
            encoding="utf-8"
        )
