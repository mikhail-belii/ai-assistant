from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path, PurePath

from pydantic import BaseModel, Field

from assistant.core.contracts import Tool, ToolContext, ToolError, ToolResult
from assistant.github_repositories import GITHUB_REPOSITORIES_DB

SECRET_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.pfx",
    "*.p12",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "*.kdbx",
    "credentials*.json",
    "secrets.*",
    ".netrc",
    ".pypirc",
    "auth_connect.log",
)
SECRET_EXCEPTIONS = (".env.example", ".env.sample", ".env.template")
HIDDEN_DIRS = frozenset(
    {"__pycache__", "node_modules", ".venv", "venv", ".git", ".idea", ".mypy_cache", ".tox"}
)
HIDDEN_SUFFIXES = (".egg-info", ".pyc")


def is_secret(path: PurePath) -> bool:
    name = path.name.lower()
    if name in SECRET_EXCEPTIONS:
        return False
    return any(fnmatch(name, pattern) for pattern in SECRET_PATTERNS)


def is_hidden(path: Path) -> bool:
    name = path.name
    return name.startswith(".") or name in HIDDEN_DIRS or name.endswith(HIDDEN_SUFFIXES)


def resolve_inside(workdir: Path, relative: str) -> Path:
    root = workdir.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ToolError(
            f"Доступ запрещён: путь '{relative}' находится за пределами папки проекта. "
            "Работать можно только с файлами внутри проекта."
        )
    return target


def _deny_app_data(target: Path, workdir: Path, data_dir: Path | None) -> None:
    root = workdir.resolve()
    default_data = (root / ".assistant").resolve()
    configured = data_dir.resolve() if data_dir is not None else default_data
    if configured != root:
        in_configured = target.is_relative_to(configured)
    else:
        parts = target.relative_to(root).parts
        first = parts[0].partition("-")[0] if parts else ""
        in_configured = first in {
            "sessions.db",
            "traces",
            "chroma_memory",
            "models.db",
            "usage.db",
            "reminders.db",
            GITHUB_REPOSITORIES_DB,
        }
    if target.is_relative_to(default_data) or in_configured:
        raise ToolError("Доступ инструментов к локальным данным и истории ассистента запрещён.")


class ListFilesArgs(BaseModel):
    path: str = Field(
        default=".", description="Папка относительно корня проекта, например '.' или 'src'"
    )


class ListFilesTool(Tool[ListFilesArgs]):
    name = "list_files"
    description = (
        "Показать файлы и папки в директории проекта. "
        "Скрытые и служебные файлы (кэш, виртуальные окружения, .git) не показываются."
    )
    args_model = ListFilesArgs

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir

    async def run(self, args: ListFilesArgs, ctx: ToolContext) -> ToolResult:
        folder = resolve_inside(ctx.workdir, args.path)
        _deny_app_data(folder, ctx.workdir, self._data_dir)
        if not folder.is_dir():
            raise ToolError(f"'{args.path}' не является папкой")
        items = [
            p.name + ("/" if p.is_dir() else "")
            for p in sorted(folder.iterdir())
            if not is_hidden(p)
        ]
        return ToolResult.ok("\n".join(items) or "(папка пуста)")


class ReadFileArgs(BaseModel):
    path: str = Field(description="Путь к файлу относительно корня проекта")


class ReadFileTool(Tool[ReadFileArgs]):
    name = "read_file"
    description = (
        "Прочитать текстовый файл проекта целиком. "
        "Файлы с секретами (.env, ключи, сертификаты) читать нельзя."
    )
    args_model = ReadFileArgs

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir

    async def run(self, args: ReadFileArgs, ctx: ToolContext) -> ToolResult:
        file = resolve_inside(ctx.workdir, args.path)
        _deny_app_data(file, ctx.workdir, self._data_dir)
        if is_secret(file):
            raise ToolError(
                f"Доступ запрещён: '{args.path}' может содержать секреты (ключи, пароли). "
                "Такие файлы агенту читать нельзя. Если нужно узнать, какие переменные "
                "используются, посмотри .env.example."
            )
        if not file.is_file():
            raise ToolError(f"Файл '{args.path}' не найден")
        text = file.read_text(encoding="utf-8", errors="replace")
        return ToolResult.ok(text if text.strip() else "(файл пуст)")
