from pathlib import Path

from assistant.app.bootstrap import project_prompt
from assistant.interfaces.commands import CommandHandler


def test_project_prompt_keeps_base_and_adds_workdir_rules(tmp_path: Path) -> None:
    assert project_prompt("base", tmp_path) == "base"
    (tmp_path / "AGENTS.md").write_text("project rules", encoding="utf-8")
    prompt = project_prompt("base", tmp_path)
    assert prompt.startswith("base")
    assert "project rules" in prompt


def test_skill_invocations_reach_runtime() -> None:
    assert not CommandHandler.is_command("/skill@bot diagnose ошибка при старте")
    assert CommandHandler.is_command("/skill")
    assert CommandHandler.is_command("/skill web-research")
