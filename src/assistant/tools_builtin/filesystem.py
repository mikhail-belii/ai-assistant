from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from assistant.core.contracts import Tool, ToolContext, ToolError, ToolResult


def resolve_inside(workdir: Path, relative: str) -> Path:
    root = workdir.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ToolError(
            f"Доступ запрещён: путь '{relative}' находится за пределами папки проекта. "
            "Работать можно только с файлами внутри проекта."
        )
    return target


class ListFilesArgs(BaseModel):
    path: str = Field(
        default=".", description="Папка относительно корня проекта, например '.' или 'src'"
    )


class ListFilesTool(Tool[ListFilesArgs]):
    name = "list_files"
    description = "Показать файлы и папки в директории проекта. Скрытые файлы не показываются."
    args_model = ListFilesArgs

    async def run(self, args: ListFilesArgs, ctx: ToolContext) -> ToolResult:
        folder = resolve_inside(ctx.workdir, args.path)
        if not folder.is_dir():
            raise ToolError(f"'{args.path}' не является папкой")
        items = [
            p.name + ("/" if p.is_dir() else "")
            for p in sorted(folder.iterdir())
            if not p.name.startswith(".")
        ]
        return ToolResult.ok("\n".join(items) or "(папка пуста)")


class ReadFileArgs(BaseModel):
    path: str = Field(description="Путь к файлу относительно корня проекта")


class ReadFileTool(Tool[ReadFileArgs]):
    name = "read_file"
    description = "Прочитать текстовый файл проекта целиком."
    args_model = ReadFileArgs

    async def run(self, args: ReadFileArgs, ctx: ToolContext) -> ToolResult:
        file = resolve_inside(ctx.workdir, args.path)
        if not file.is_file():
            raise ToolError(f"Файл '{args.path}' не найден")
        text = file.read_text(encoding="utf-8", errors="replace")
        return ToolResult.ok(text if text.strip() else "(файл пуст)")
