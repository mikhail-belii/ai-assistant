"""Категории системных выводов консоли и управление их видимостью."""

from __future__ import annotations

from enum import StrEnum

_ON = frozenset({"on", "true", "yes", "вкл", "да"})
_OFF = frozenset({"off", "false", "no", "выкл", "нет"})


class OutputCategory(StrEnum):
    RUNTIME = "runtime"
    MODEL = "model"
    PROMPT = "prompt"
    MEMORY = "memory"
    HISTORY = "history"
    STEPS = "steps"
    CONTEXT = "context"
    APPROVAL = "approval"
    TOOLS = "tools"
    ERRORS = "errors"
    SECURITY = "security"
    SUMMARY = "summary"


# Категории, скрытые по умолчанию: диагностические и слишком шумные для обычного чата.
# Включаются командой /show <категория> on.
DEFAULT_HIDDEN: frozenset[OutputCategory] = frozenset(
    {
        OutputCategory.PROMPT,
        OutputCategory.MEMORY,
        OutputCategory.HISTORY,
        OutputCategory.STEPS,
    }
)


CATEGORY_DESCRIPTIONS: dict[OutputCategory, str] = {
    OutputCategory.RUNTIME: "очередь, паузы, подсказка команд",
    OutputCategory.MODEL: "выбранная модель",
    OutputCategory.PROMPT: "системный промпт",
    OutputCategory.MEMORY: "найденная память",
    OutputCategory.HISTORY: "история чата",
    OutputCategory.STEPS: "шаги и токены LLM",
    OutputCategory.CONTEXT: "сжатие контекста",
    OutputCategory.APPROVAL: "запросы подтверждения",
    OutputCategory.TOOLS: "вызовы и результаты инструментов",
    OutputCategory.ERRORS: "ошибки",
    OutputCategory.SECURITY: "попытки внедрения инструкций",
    OutputCategory.SUMMARY: "итог задачи",
}


def parse_switch(text: str) -> bool | None:
    value = text.strip().lower()
    if value in _ON:
        return True
    if value in _OFF:
        return False
    return None


class OutputFilter:
    """Категории системных выводов, которые видит пользователь."""

    def __init__(self) -> None:
        self._visible: set[OutputCategory] = set(OutputCategory) - DEFAULT_HIDDEN

    def enabled(self, category: OutputCategory) -> bool:
        return category in self._visible

    def set(self, category: OutputCategory, enabled: bool) -> None:
        if enabled:
            self._visible.add(category)
        else:
            self._visible.discard(category)

    def toggle(self, category: OutputCategory) -> bool:
        enabled = not self.enabled(category)
        self.set(category, enabled)
        return enabled

    def set_all(self, enabled: bool) -> None:
        self._visible = set(OutputCategory) if enabled else set()

    def describe(self) -> str:
        lines = ["Системные выводы:"]
        for category, description in CATEGORY_DESCRIPTIONS.items():
            state = "on " if self.enabled(category) else "off"
            lines.append(f"  {category.value:<10} {state} — {description}")
        lines.append("Управление: /show <категория> [on|off], например /show tools off")
        return "\n".join(lines)


__all__ = [
    "CATEGORY_DESCRIPTIONS",
    "DEFAULT_HIDDEN",
    "OutputCategory",
    "OutputFilter",
    "parse_switch",
]
