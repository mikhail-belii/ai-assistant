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


class RememberArgs(BaseModel):
    text: str = Field(
        description=(
            "Один самостоятельный факт, понятный без контекста. Формулируй кратко, "
            "но с нужными деталями (что, где, почему). Не сохраняй секреты и временные данные."
        )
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
        "Сохранить факт в долговременную память. Вызывай проактивно, без просьбы "
        "пользователя и без разрешения, когда узнаёшь что-то, что пригодится в будущих "
        "сессиях: предпочтения и ограничения владельца, знания о проекте и окружении, "
        "принятые решения и их причины, ошибки и способы их исправления, договорённости "
        "и важные итоги задач. Перед финальным ответом проверь, не узнал ли ты что-то новое. "
        "Одна запись — один факт; если фактов несколько, вызови инструмент несколько раз. "
        "Категории: preference, knowledge, error, notes, general. "
        "Не сохраняй секреты, содержимое .env, временные данные и огромные логи."
    )
    args_model = RememberArgs
    risk = RiskLevel.SAFE

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def run(self, args: RememberArgs, ctx: ToolContext) -> ToolResult:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        item = MemoryItem(
            text=args.text,
            tags=tags,
            category=args.category,
            session_id=ctx.task.session_id,
            task_text=ctx.task.text,
            created_at=datetime.now(UTC),
        )
        await self._store.remember(item)
        preview = args.text[:80]
        if len(args.text) > 80:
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
