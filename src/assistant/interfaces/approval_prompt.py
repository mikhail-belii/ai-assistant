from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from textwrap import indent
from typing import cast
from unicodedata import category

from pydantic import ValidationError

from assistant.core.contracts import RiskLevel, Task, ToolCall
from assistant.github_workflows import WORKFLOW_MESSAGE, WORKFLOW_PATH, WorkflowOptions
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
    if call.name in {"calendar_access", "github_access"}:
        resource = "к личному календарю" if call.name == "calendar_access" else "к GitHub"
        action = f"Разрешить доступ {resource} для этого запроса"
        impact = "Выбранная модель получит поручение и данные, нужные для ответа."
        explanation = "Поручение владельца\n" + " ".join(task.text.split())
        details.append(
            f"Модель — {call.arguments['model']}\nСервер модели — {call.arguments['host']}"
        )
    elif call.name == "github_allow_repository":
        action = "Разрешить доступ к репозиторию GitHub"
        impact = (
            "Ассистент сохранит доступ к этому репозиторию для будущих запросов. "
            "Операции записи потребуют отдельного подтверждения."
        )
        details.append(f"Репозиторий — {call.arguments['repository']}")
    elif call.name == "github_create_repository":
        action = "Создать репозиторий GitHub"
        public = call.arguments.get("visibility") == "public"
        impact = (
            "Любой пользователь интернета сможет открыть репозиторий и начальный README."
            if public
            else "GitHub создаст закрытый репозиторий с начальным README."
        )
        details.extend(
            [
                f"Владелец — {call.arguments.get('owner', '')}",
                f"Имя — {call.arguments.get('name', '')}",
                "Видимость — публичный" if public else "Видимость — закрытый",
            ]
        )
        if call.arguments.get("description"):
            details.append(f"Описание — {call.arguments['description']}")
        impact += " После проверки репозиторий будет добавлен в список разрешённых."
    elif call.name == "github_publish_workflow":
        action = "Добавить GitHub Actions в новую ветку"
        base = str(call.arguments["base"])
        workflow = WorkflowOptions.model_validate(call.arguments["workflow"])
        trigger = (
            f"после включения файла в основную ветку — вручную или при push в {base}"
            if workflow.trigger == "default-branch-push"
            else "вручную после включения файла в основную ветку"
        )
        impact = (
            "Создание ветки может запустить уже настроенные автоматизации GitHub. "
            "Новый workflow выполняет выбранные команды проекта на раннере GitHub."
        )
        details.extend(
            [
                f"Репозиторий — {call.arguments['repository']}",
                f"Основная ветка — {base}",
                f"Исходный коммит — {call.arguments['base_sha']}",
                f"Новая ветка — {call.arguments['branch']}",
                f"Запуск — {trigger}",
                f"Сообщение коммита — {WORKFLOW_MESSAGE}",
                f"Файл {WORKFLOW_PATH}\n" + indent(workflow.render(base), "    "),
            ]
        )
    elif call.name == "github_publish_commit":
        action = "Создать коммит и опубликовать новую ветку в GitHub"
        impact = "Создание ветки может запустить уже настроенные автоматизации GitHub."
        details.extend(
            [
                f"Репозиторий — {call.arguments.get('repository', '')}",
                f"Исходная ветка — {call.arguments.get('base', '')}",
                f"Исходный коммит — {call.arguments.get('base_sha', '')}",
                f"Новая ветка — {call.arguments.get('branch', '')}",
                f"Сообщение коммита — {call.arguments.get('message', '')}",
            ]
        )
        files = call.arguments.get("files")
        if isinstance(files, list):
            for file in cast(list[dict[str, str]], files):
                details.append(f"Файл {file['path']}\n" + indent(_visible(file["content"]), "    "))
    elif call.name in {"github_submit_pull_review", "github_merge_pull"}:
        details.extend(
            [
                f"Репозиторий — {call.arguments.get('repository', '')}",
                f"Pull request — #{call.arguments.get('number', '')}",
                f"Проверенный коммит — {call.arguments.get('head_sha', '')}",
            ]
        )
        if call.name == "github_merge_pull":
            action = "Слить pull request в GitHub"
            impact = (
                "GitHub добавит изменения в целевую ветку после проверки её правил. "
                "Слияние может запустить настроенные автоматизации."
            )
            details.extend(
                [
                    f"Целевая ветка — {call.arguments.get('base', '')}",
                    f"Коммит целевой ветки — {call.arguments.get('base_sha', '')}",
                    f"Способ слияния — {call.arguments.get('method', 'merge')}",
                ]
            )
        else:
            action = "Опубликовать ревью pull request"
            impact = "Ревью увидят участники репозитория с доступом к этому PR."
            events = {
                "COMMENT": "Комментарий",
                "APPROVE": "Одобрение",
                "REQUEST_CHANGES": "Запрос изменений",
            }
            event = str(call.arguments.get("event", "COMMENT"))
            details.append(f"Решение — {events.get(event, event)}")
            body = call.arguments.get("body")
            if isinstance(body, str) and body:
                details.append("Текст ревью\n" + indent(_visible(body), "    "))
    elif call.name in {"github_create_issue", "github_create_pull", "github_create_draft_pull"}:
        action = {
            "github_create_issue": "Создать issue",
            "github_create_pull": "Открыть pull request для ревью",
            "github_create_draft_pull": "Открыть черновик pull request",
        }[call.name]
        impact = "Запись будет видна пользователям с доступом к этому репозиторию."
        details.extend(
            [
                f"Репозиторий — {call.arguments.get('repository', '')}",
                f"Заголовок — {call.arguments.get('title', '')}",
            ]
        )
        if call.name != "github_create_issue":
            details.append(
                f"Из ветки {call.arguments.get('head', '')} в {call.arguments.get('base', '')}"
            )
        body = call.arguments.get("body")
        if isinstance(body, str) and body:
            details.append("Текст публикации\n" + indent(_visible(body), "    "))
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
