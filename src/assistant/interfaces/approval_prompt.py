from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from textwrap import indent
from unicodedata import category

from pydantic import ValidationError

from assistant.core.contracts import RiskLevel, Task, ToolCall
from assistant.google_calendar import CalendarRecurrence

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


def _calendar_time(value: object, *, end: bool = False) -> str:
    if isinstance(value, str):
        try:
            if len(value) == 10:
                day = date.fromisoformat(value) - timedelta(days=int(end))
                return f"{day:%d.%m.%Y} (весь день)"
            moment = datetime.fromisoformat(value)
            if moment.tzinfo is not None:
                return f"{moment:%d.%m.%Y в %H:%M:%S %Z}"
        except (ValueError, OverflowError):
            pass
    return "время не указано или некорректно"


def format_approval(task: Task, call: ToolCall, risk: RiskLevel) -> str:
    reason = call.arguments.get("reason")
    if isinstance(reason, str) and reason.strip():
        explanation = "Зачем агент просит\n" + " ".join(reason.split())
    else:
        explanation = "Агент не указал причину."
        if task.text.strip():
            explanation += "\n\nИсходное поручение\n" + " ".join(task.text.split())

    details: list[str] = []
    if call.name == "calendar_access":
        action = "Разрешить доступ к личному календарю для этого запроса"
        impact = "Выбранная модель получит поручение и данные календаря, нужные для ответа."
        explanation = "Поручение владельца\n" + " ".join(task.text.split())
        details.append(
            f"Модель — {call.arguments['model']}\nСервер модели — {call.arguments['host']}"
        )
    elif call.name == "run_command":
        action = "Выполнить команду в корне проекта"
        impact = (
            "Команда может читать и изменять доступные ей файлы. "
            "Локальная оболочка использует права запущенного приложения."
        )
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
    elif call.name in {"calendar_create_event", "calendar_cancel_event"}:
        effect = call.arguments.get("effect")
        series = call.arguments.get("scope") == "series"
        if call.name == "calendar_create_event":
            action = "Создать событие в Google Calendar"
            impact = "Запись появится в основном календаре."
            recurrence = call.arguments.get("recurrence")
            if recurrence is not None:
                series = True
                action = "Создать серию событий в Google Calendar"
                impact = "В основном календаре появятся повторяющиеся события."
                try:
                    details.append(CalendarRecurrence.model_validate(recurrence).describe())
                except ValidationError:
                    details.append("Параметры повторения некорректны.")
        elif effect == "remove":
            action = (
                "Убрать всю серию из вашего Google Calendar"
                if series
                else "Убрать приглашённое событие из вашего Google Calendar"
            )
            impact = (
                "Изменение касается вашего участия во всей серии. "
                "Google может уведомить организатора."
                if series
                else "Изменение касается вашего участия. Google может уведомить организатора."
            )
        else:
            action = (
                "Отменить всю серию в Google Calendar"
                if series
                else "Отменить событие в Google Calendar"
            )
            impact = (
                "Google уведомит приглашённых об отмене."
                if effect == "notify"
                else "Запись будет удалена из основного календаря."
            )
            if series:
                impact = f"Отмена затронет все вхождения серии. {impact}"
        if call.name == "calendar_cancel_event":
            details.append("Объём отмены — вся серия" if series else "Объём отмены — одна дата")
        title = call.arguments.get("title")
        if isinstance(title, str):
            details.append("Событие\n" + " ".join(title.split()))
        if series:
            details.append("Время первого события серии")
        details.append(
            f"Начало — {_calendar_time(call.arguments.get('start'))}\n"
            f"Окончание — {_calendar_time(call.arguments.get('end'), end=True)}"
        )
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
