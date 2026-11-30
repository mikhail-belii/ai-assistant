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


@pytest.mark.parametrize(
    "name", [".env", ".env.local", "server.pem", "deploy.key", "id_rsa", "credentials.json"]
)
async def test_secrets_cannot_be_read(registry: ToolRegistry, ctx: ToolContext, name: str) -> None:
    (ctx.workdir / name).write_text("SECRET", encoding="utf-8")

    result = await registry.execute(call("read_file", path=name), ctx)

    assert result.is_error
    assert "секреты" in result.content
    assert "SECRET" not in result.content


async def test_secret_check_survives_tricky_paths(registry: ToolRegistry, ctx: ToolContext) -> None:
    result = await registry.execute(call("read_file", path="src/../.ENV"), ctx)

    assert result.is_error
    assert "секреты" in result.content


async def test_env_example_is_readable(registry: ToolRegistry, ctx: ToolContext) -> None:
    (ctx.workdir / ".env.example").write_text("OPENAI_API_KEY=", encoding="utf-8")

    result = await registry.execute(call("read_file", path=".env.example"), ctx)

    assert result.content == "OPENAI_API_KEY="


async def test_service_folders_are_hidden(registry: ToolRegistry, ctx: ToolContext) -> None:
    for folder in ("__pycache__", "node_modules", "pkg.egg-info"):
        (ctx.workdir / folder).mkdir()

    result = await registry.execute(call("list_files"), ctx)

    assert result.content.splitlines() == ["README.md", "src/"]


@pytest.mark.parametrize("name", [".assistant", "custom_data"])
async def test_application_data_is_inaccessible_to_file_tools(ctx: ToolContext, name: str) -> None:
    data = ctx.workdir / name
    data.mkdir()
    (data / "sessions.db").write_text("private", encoding="utf-8")
    registry = ToolRegistry([ListFilesTool(data), ReadFileTool(data)])

    for request in (call("list_files", path=name), call("read_file", path=f"{name}/sessions.db")):
        result = await registry.execute(request, ctx)
        assert result.is_error
        assert "private" not in result.content
