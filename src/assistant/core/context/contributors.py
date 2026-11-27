from __future__ import annotations

import logging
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
from assistant.skills.invocation import skill_request

logger = logging.getLogger(__name__)


MEMORY_POLICY = """## Долговременная память
У тебя есть долговременная память (`remember`, `forget`, `clear_all`), и сохранённое \
автоматически подмешивается в контекст. Сохраняй новое сам, без просьбы и без разрешения \
владельца: `remember` — безопасное действие.

Что сохранять:
- `preference` — устойчивые предпочтения и правила владельца: язык, стиль и формат ответов, \
инструменты, соглашения по коду, ограничения, как к нему обращаться;
- `knowledge` — знания о проекте и окружении: стек, архитектура, команды запуска и тестов, \
принятые решения и их причины, внешние сервисы и настройки (без секретов);
- `error` — ошибки и их решения: симптом, причина, исправление или обход, чтобы не повторять;
- `notes` — договорённости, поручения и важные итоги: что решили, что сделать позже, \
что владелец просил не забыть;
- `general` — прочие долговечные факты: имя, роль, часовой пояс, важные даты.

Сохраняй, когда:
- владелец сообщил факт о себе, проекте, предпочтение или ограничение;
- ты принял техническое решение, выяснил важную особенность проекта или нашёл рабочую команду;
- ошибка исправлена или найден её обход;
- задача завершена и остался полезный вывод или договорённость.

Перед финальным ответом проверь: пригодится ли что-то из этого в будущих сессиях? \
Если да — вызови `remember`, не откладывая.

Как формулировать:
- одна запись — один факт, понятный без истории диалога, до 300 символов;
- пиши содержательно и самодостаточно: кто/что, где, в каком контексте, почему и что \
из этого следует;
- называй сущности явно — технологии, файлы, команды, ошибки, имена; вместо «это», \
«там», «он» используй конкретные слова, чтобы факт находился по разным формулировкам;
- сохраняй условия, причины и результат: они делают embedding информативнее;
- не добавляй приветствия, вежливость, обращения и воду — они не помогают поиску;
- служебные указания вроде «при ответах про транспорт учитывай…» передавай в \
`instruction`, а не в `text`: они не участвуют в векторном поиске;
- указывай подходящую категорию и 1–3 тега;
- не сохраняй секреты (пароли, токены, ключи), содержимое `.env`, временные данные \
и огромные логи;
- не дублируй уже сохранённое; если факт устарел — сначала `forget` старую запись, \
затем `remember` новую.

Пример: не «любит кофе», а «Владелец пьёт кофе без сахара по утрам и предпочитает \
арабику».

Если сомневаешься, сохранять ли, — сохраняй: лишняя полезная запись лучше забытого \
важного факта. Если фактов несколько, сделай несколько вызовов `remember`."""


class MemoryPolicyContributor:
    """Напоминает агенту, что и когда proactively сохранять в долговременную память."""

    async def contribute(self, task: Task) -> str | None:
        return MEMORY_POLICY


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
        request = skill_request(task.text)
        if request is not None and any(skill.name == request[0] for skill in skills):
            lines.extend(("", f"## Вызванный скилл: {request[0]}", self._catalog.load(request[0])))
        elif request is not None:
            lines.append("Запрошенный скилл отсутствует. Сообщи об этом и перечисли доступные.")
        return "\n".join(lines)


class MemoryContributor:
    def __init__(self, store: MemoryStore, limit: int = 10) -> None:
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
        for item in items:
            line = f"- {item.text}"
            if item.instruction:
                line += f" — {item.instruction}"
            lines.append(f"{line} (score={item.score:.2f})")
        # Выводим в консоль что прочитано из памяти
        print("\n[Прочитано из памяти]")
        for item in items:
            line = f"  - {item.text}"
            if item.instruction:
                line += f" — {item.instruction}"
            print(f"{line} (score={item.score:.2f})")
        print()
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
