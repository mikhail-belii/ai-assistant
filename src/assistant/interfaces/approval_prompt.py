from __future__ import annotations

import json
from textwrap import indent
from unicodedata import category

from assistant.core.contracts import RiskLevel, Task, ToolCall

_RISK_LABELS = {
    RiskLevel.SAFE: "низкий",
    RiskLevel.WRITE: "изменение данных",
    RiskLevel.DANGEROUS: "высокий",
}


def _visible(text: str) -> str:
    # Show terminal escapes and direction overrides without letting them affect the display.
    return "".join(
        ascii(char)[1:-1] if char not in "\n\t" and category(char) in {"Cc", "Cf"} else char
        for char in text
    )


def format_approval(task: Task, call: ToolCall, risk: RiskLevel) -> str:
    reason = call.arguments.get("reason")
    if isinstance(reason, str) and reason.strip():
        explanation = "Зачем агент просит\n" + " ".join(reason.split())
    else:
        explanation = "Агент не указал причину."
        if task.text.strip():
            explanation += "\n\nИсходное поручение\n" + " ".join(task.text.split())

    details: list[str] = []
    if call.name == "run_command":
        action = "Выполнить команду в корне проекта"
        impact = "Команда может читать и изменять файлы в пределах доступов песочницы."
        command = call.arguments.get("command")
        if isinstance(command, str) and command.strip():
            details.append("Команда\n" + indent(_visible(command), "    "))
        timeout = call.arguments.get("timeout_s")
        if isinstance(timeout, (int, float)):
            details.append(f"Лимит времени — {timeout:g} с")
        else:
            details.append("Лимит времени — по настройке песочницы")
    elif call.name == "clear_all":
        action = "Очистить долговременную память"
        impact = "Все сохранённые воспоминания будут удалены."
    else:
        action = f"Запустить инструмент {call.name}"
        impact = ""
        for name, value in call.arguments.items():
            if name != "reason":
                rendered = (
                    value
                    if isinstance(value, str)
                    else json.dumps(value, ensure_ascii=False, default=str)
                )
                details.append(f"{name}\n" + indent(_visible(rendered), "    "))

    if call.invalid_arguments is not None:
        details.append("Инструмент получил некорректные аргументы.")
    risk_text = f"Риск — {_RISK_LABELS[risk]}"
    if impact:
        risk_text += f"\n{impact}"
    return _visible("\n\n".join((action, explanation, risk_text, *details)))
