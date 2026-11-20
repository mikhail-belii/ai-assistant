from pathlib import Path

import pytest

from assistant.core.contracts import Task, ToolContext
from assistant.core.tools import ToolRegistry
from assistant.testing import call
from assistant.tools_builtin import ListFilesTool, ReadFileTool


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry([ListFilesTool(), ReadFileTool()])


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    (tmp_path / "src").mkdir()
    (tmp_path / "README.md").write_text("Привет", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    return ToolContext(task=Task(text="t"), workdir=tmp_path)


async def test_list_files_hides_dotfiles(registry: ToolRegistry, ctx: ToolContext) -> None:
    result = await registry.execute(call("list_files"), ctx)

    assert result.content.splitlines() == ["README.md", "src/"]


async def test_read_file(registry: ToolRegistry, ctx: ToolContext) -> None:
    result = await registry.execute(call("read_file", path="README.md"), ctx)

    assert result.content == "Привет"
    assert not result.is_error


async def test_cannot_escape_workdir(registry: ToolRegistry, ctx: ToolContext) -> None:
    result = await registry.execute(call("read_file", path="../../etc/passwd"), ctx)

    assert result.is_error
    assert "за пределами папки проекта" in result.content
    assert "Error" not in result.content


async def test_empty_file_is_explicit(registry: ToolRegistry, ctx: ToolContext) -> None:
    (ctx.workdir / "empty.txt").write_text("", encoding="utf-8")

    result = await registry.execute(call("read_file", path="empty.txt"), ctx)

    assert result.content == "(файл пуст)"


async def test_missing_file_is_a_clean_error(registry: ToolRegistry, ctx: ToolContext) -> None:
    result = await registry.execute(call("read_file", path="nope.txt"), ctx)

    assert result.is_error
    assert result.content == "Файл 'nope.txt' не найден"
