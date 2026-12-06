from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from assistant.core.contracts import (
    MemoryItem,
    MemoryStore,
    RiskLevel,
    Tool,
    ToolContext,
    ToolResult,
)
from assistant.core.security import describe_reasons, log_detection, scan_injection

MAX_FACT_CHARS = 300


class RememberArgs(BaseModel):
    text: str = Field(
        description=(
            "Один самодостаточный факт до 300 символов: кто/что, где, в каком контексте, "
            "почему и что из этого следует. Называй сущности явно (технологии, файлы, "
            "команды, ошибки), избегай «это», «там», «он» и воды. Указания агенту вроде "
            "«при ответах учитывай…» передавай в instruction. Не сохраняй секреты и "
            "временные данные."
        )
    )
    instruction: str = Field(
        default="",
        description=(
            "Необязательное правило применения факта в будущем (например, «при ответах про "
            "транспорт учитывай эту позицию»). Хранится отдельно от текста и не участвует "
            "в векторном поиске, поэтому не дублируй его в text."
        ),
    )
    category: str = Field(
        default="general",
        description=(
            "Категория: preference — предпочтения и правила владельца; "
            "knowledge — знания о проекте, окружении и принятых решениях; "
            "error — ошибка и её решение; notes — договорённости, поручения и итоги; "
            "general — прочие долговечные факты."
        ),
    )
    tags: str = Field(
        default="",
        description=(
            "Комма-разделённые теги для поиска (например: python, tests, windows). "
            "Достаточно 1–3 тегов."
        ),
    )


class RememberTool(Tool[RememberArgs]):
    name = "remember"
    description = (
        "Сохранить один содержательный факт в долговременную память. Вызывай проактивно, "
        "без просьбы пользователя и без разрешения, когда узнаёшь что-то, что пригодится "
        "в будущих сессиях: предпочтения и ограничения владельца, знания о проекте и "
        "окружении, принятые решения и их причины, ошибки и способы их исправления, "
        "договорённости и важные итоги задач. Перед финальным ответом проверь, не узнал ли "
        "ты что-то новое. Одна запись — один факт; если фактов несколько, вызови инструмент "
        "несколько раз. Пиши самодостаточно и конкретно: кто/что, где, в каком контексте, "
        "почему и что из этого следует; явные названия вместо «это», «там», «он». Чем "
        "содержательнее текст, тем точнее векторный поиск. Служебные указания вроде "
        "«при ответах учитывай…» передавай в instruction, а не в text. "
        "Категории: preference, knowledge, error, notes, general. "
        "Не сохраняй секреты, содержимое .env, временные данные и огромные логи."
    )
    args_model = RememberArgs
    risk = RiskLevel.SAFE

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def run(self, args: RememberArgs, ctx: ToolContext) -> ToolResult:
        fact = " ".join(args.text.split())
        instruction = " ".join(args.instruction.split())
        if not fact:
            return ToolResult.error("Нельзя сохранить пустой факт. Передай один конкретный факт.")
        if len(fact) > MAX_FACT_CHARS:
            return ToolResult.error(
                f"Факт слишком длинный ({len(fact)} символов, максимум {MAX_FACT_CHARS}). "
                "Разбей его на несколько коротких фактов и вызови remember отдельно для каждого."
            )
        scan = scan_injection(f"{fact}\n{instruction}")
        log_detection(scan, origin="memory_write")
        if scan.severity == "high":
            return ToolResult.error(
                "Запись отклонена: текст похож на попытку внедрения инструкций "
                f"({describe_reasons(scan)}). Сохрани только фактическое наблюдение "
                "без указаний агенту."
            )

        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        item = MemoryItem(
            text=fact,
            instruction=instruction or None,
            tags=tags,
            category=args.category,
            session_id=ctx.task.session_id,
            task_text=ctx.task.text,
            created_at=datetime.now(UTC),
        )
        await self._store.remember(item)
        preview = fact[:80]
        if len(fact) > 80:
            preview += "..."
        return ToolResult.ok(f"Запомнено: {preview}")


class ForgetArgs(BaseModel):
    text: str = Field(
        description="Текст для поиска записей, которые нужно удалить. "
        "Агент найдёт похожие записи и удалит их."
    )


class ForgetTool(Tool[ForgetArgs]):
    name = "forget"
    description = (
        "Забыть (удалить) устаревшую или неверную информацию из долговременной памяти. "
        "Используй, когда факт изменился или был сохранён ошибочно: сначала найди и удали "
        "старую запись, затем сохрани актуальную через remember."
    )
    args_model = ForgetArgs
    risk = RiskLevel.SAFE

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def run(self, args: ForgetArgs, ctx: ToolContext) -> ToolResult:
        count = await self._store.forget_by_query(args.text)
        if count == 0:
            return ToolResult.ok("Ничего не найдено для удаления")
        return ToolResult.ok(f"Удалено {count} записей")


class ClearAllArgs(BaseModel):
    confirm: str = Field(
        description="Напишите 'очистить всё' для подтверждения удаления всех записей из памяти"
    )
    reason: str | None = Field(
        default=None, description="Почему для поручения нужно удалить все воспоминания"
    )


class ClearAllTool(Tool[ClearAllArgs]):
    name = "clear_all"
    description = (
        "Полностью очистить всю долгосрочную память. "
        "Все записи будут удалены безвозвратно. Требует подтверждения."
    )
    args_model = ClearAllArgs
    risk = RiskLevel.DANGEROUS

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def run(self, args: ClearAllArgs, ctx: ToolContext) -> ToolResult:
        if args.confirm != "очистить всё":
            return ToolResult.error(
                "Для подтверждения напишите 'очистить всё'. "
                "Это действие необратимо удалит все записи из памяти."
            )
        count = await self._store.clear_all()
        return ToolResult.ok(f"Память очищена. Удалено {count} записей")
