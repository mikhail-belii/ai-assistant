from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, Field

from assistant.core.contracts import (
    MemoryStore,
    SkillCatalog,
    Task,
    Tool,
    ToolContext,
    ToolError,
    ToolResult,
)


class StaticSection:
    def __init__(self, text: str) -> None:
        self._text = text

    async def contribute(self, task: Task) -> str | None:
        return self._text


class DynamicSection:
    def __init__(self, build: Callable[[Task], str | None]) -> None:
        self._build = build

    async def contribute(self, task: Task) -> str | None:
        return self._build(task)


class SkillsContributor:
    def __init__(self, catalog: SkillCatalog) -> None:
        self._catalog = catalog

    async def contribute(self, task: Task) -> str | None:
        skills = sorted(self._catalog.list_skills(), key=lambda s: s.name)
        if not skills:
            return None
        lines = [
            "## Скиллы",
            "Скилл — это подробная инструкция для определённого типа задач. "
            "Если задача подходит под описание скилла, сначала загрузи его полный текст "
            "инструментом load_skill и следуй ему.",
            "",
        ]
        lines += [f"- {skill.name}: {skill.description}" for skill in skills]
        return "\n".join(lines)


class MemoryContributor:
    def __init__(self, store: MemoryStore, limit: int = 5) -> None:
        self._store = store
        self._limit = limit

    async def contribute(self, task: Task) -> str | None:
        items = await self._store.recall(task.text, limit=self._limit)
        if not items:
            return None
        lines = [
            "## Что ты помнишь",
            "Сведения из долговременной памяти, которые могут относиться к задаче:",
            "",
        ]
        lines += [f"- {item.text}" for item in items]
        return "\n".join(lines)


class LoadSkillArgs(BaseModel):
    name: str = Field(description="Имя скилла из списка в системном промпте")


class LoadSkillTool(Tool[LoadSkillArgs]):
    name = "load_skill"
    description = "Загрузить полный текст скилла (инструкции для типа задач) по его имени."
    args_model = LoadSkillArgs

    def __init__(self, catalog: SkillCatalog) -> None:
        self._catalog = catalog

    async def run(self, args: LoadSkillArgs, ctx: ToolContext) -> ToolResult:
        known = {skill.name for skill in self._catalog.list_skills()}
        if args.name not in known:
            available = ", ".join(sorted(known)) or "нет"
            raise ToolError(f"Скилл '{args.name}' не найден. Доступные скиллы: {available}")
        return ToolResult.ok(self._catalog.load(args.name))
