from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from assistant.app.bootstrap import build_sandbox
from assistant.calendar_privacy import explicit_calendar_question
from assistant.config import Settings
from assistant.core.contracts import Message
from assistant.core.models import (
    ModelProfile,
    ModelRegistry,
    ModelRegistryError,
    ProfileInfo,
    check_profile,
)
from assistant.core.runtime import AgentRuntime
from assistant.env_file import ConfigWriteError, write_env_values
from assistant.github import explicit_github_question
from assistant.google_calendar import (
    CalendarCredentials,
    CalendarError,
    GoogleCalendar,
    calendar_token_file,
)
from assistant.harness import DockerSandbox
from assistant.harness.session_index import SessionIndex
from assistant.interfaces.display import OutputCategory, OutputFilter, parse_switch
from assistant.interfaces.google_calendar_auth import (
    CALENDAR_API_SETUP,
    CONSENT_NOTICE,
    PERSONAL_SETUP,
    authorize_calendar,
    has_calendar_client,
    prepare_calendar_settings,
    revoke_calendar,
)
from assistant.observability.cost import format_cost_usd
from assistant.observability.usage import get_usage_store
from assistant.skills.invocation import skill_request, web_research_query
from assistant.tools_builtin.github import CreateGitHubRepositoryTool

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_CONTEXT_WINDOW = 8192
MAX_ATTEMPTS = 3
YES = frozenset({"y", "yes", "д", "да"})

_TRUE = frozenset({"true", "1", "yes", "on", "да", "вкл"})
_FALSE = frozenset({"false", "0", "no", "off", "нет", "выкл"})
_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


@dataclass(frozen=True)
class ConfigSetting:
    """Пользовательская настройка, которую можно менять командой /config."""

    name: str
    label: str
    kind: str  # choice | bool | int | float | str
    choices: tuple[str, ...] = ()
    restart: bool = True
    help: str = ""


CONFIG_SETTINGS: dict[str, ConfigSetting] = {
    "sandbox_backend": ConfigSetting(
        "sandbox_backend",
        "Песочница команд: local или docker",
        "choice",
        ("local", "docker"),
        restart=False,
        help="docker — изолированный контейнер",
    ),
    "sandbox_image": ConfigSetting(
        "sandbox_image",
        "Образ Docker-песочницы",
        "str",
        restart=False,
        help="например python:3.12-slim",
    ),
    "sandbox_network": ConfigSetting(
        "sandbox_network",
        "Сеть Docker-песочницы",
        "choice",
        ("none", "bridge"),
        restart=False,
        help="none — изоляция, bridge — доступ в сеть",
    ),
    "log_level": ConfigSetting(
        "log_level",
        "Уровень логирования",
        "choice",
        ("debug", "info", "warning", "error", "critical"),
        restart=False,
    ),
    "ui_color": ConfigSetting(
        "ui_color",
        "Акцентный цвет интерфейса",
        "str",
        restart=False,
        help="orange/blue/green/cyan/purple/pink/red/yellow/gray, #RRGGBB или 0–255",
    ),
    "web_profile": ConfigSetting(
        "web_profile",
        "Профиль веб-поиска",
        "choice",
        ("protected", "adult"),
        help="protected — фильтр нежелательного контента",
    ),
    "memory_enabled": ConfigSetting(
        "memory_enabled",
        "Долговременная память",
        "bool",
    ),
    "memory_recall_limit": ConfigSetting(
        "memory_recall_limit",
        "Сколько воспоминаний попадает в контекст",
        "int",
    ),
    "memory_recall_threshold": ConfigSetting(
        "memory_recall_threshold",
        "Порог релевантности памяти (0–1)",
        "float",
    ),
    "reminder_timezone": ConfigSetting(
        "reminder_timezone",
        "Часовой пояс напоминаний и календаря",
        "str",
        help="например Asia/Tomsk",
    ),
    "dota2_user_agent": ConfigSetting(
        "dota2_user_agent",
        "Контактный User-Agent для Liquipedia",
        "str",
    ),
}


class Prompter(Protocol):
    async def say(self, text: str) -> None: ...

    async def ask(
        self, question: str, *, secret: bool = False, default: str | None = None
    ) -> str: ...


@dataclass
class ChatState:
    session_id: str
    model: str | None = None
    outputs: OutputFilter = field(default_factory=OutputFilter)
    session_changed: bool = False


class WizardCancelled(Exception):
    pass


Handler = Callable[[str, ChatState, Prompter], Awaitable[None]]


class CommandHandler:
    def __init__(
        self,
        runtime: AgentRuntime,
        *,
        local_calendar: bool = True,
        settings: Settings | None = None,
        session_index: SessionIndex | None = None,
        workdir: Path | None = None,
    ) -> None:
        self._runtime = runtime
        self._local_calendar = local_calendar
        self._settings = settings
        self._session_index = session_index
        self._workdir = workdir
        self._commands: dict[str, tuple[Handler, str]] = {
            "/help": (self._help, "список команд"),
            "/models": (self._models, "доступные модели"),
            "/model": (self._model, "показать или сменить модель этого чата: /model <имя>"),
            "/default": (self._default, "сделать модель моделью по умолчанию: /default <имя>"),
            "/add_provider": (self._add_provider, "добавить модель (пошаговый мастер)"),
            "/remove_provider": (self._remove_provider, "удалить добавленную модель"),
            "/check": (self._check, "проверить, что модель отвечает: /check <имя>"),
            "/new": (self._new, "начать новый чат (старый сохраняется)"),
            "/clear": (self._clear, "очистить историю текущего чата"),
            "/chats": (self._chats, "чаты каталога: /chats [номер или ID]"),
            "/skill": (self._skill_help, "вызвать скилл: /skill <имя> [задача]"),
            "/logs": (self._logs, "уровень видимости логов: /logs [debug/info/warning/error]"),
            "/config": (
                self._config,
                "настройки: /config [list|get <имя>|set <имя> <значение>]",
            ),
            "/usage": (
                self._usage,
                "учёт токенов и стоимости за today/7d: /usage [today|7d]",
            ),
            "/show": (self._show, "видимость системных выводов: /show [категория] [on|off]"),
            "/sandbox": (self._sandbox, "песочница: /sandbox [local|docker|образ|check|suggest]"),
            "/calendar": (
                self._calendar,
                "подключение Google Calendar: /calendar [status|connect|disconnect]",
            ),
            "/github": (
                self._github,
                "режим доступа и запросы GitHub: /github [status|ask <вопрос>]",
            ),
        }

    @property
    def registry(self) -> ModelRegistry:
        return self._runtime.models

    @staticmethod
    def is_command(text: str) -> bool:
        if (
            explicit_calendar_question(text) is not None
            or explicit_github_question(text) is not None
        ):
            return False
        request = skill_request(text)
        if request and request[0] and request[0] != "web-research":
            return False
        return text.strip().startswith("/") and web_research_query(text) is None

    async def handle(self, text: str, state: ChatState, io: Prompter) -> None:
        name, _, argument = text.strip().partition(" ")
        command = self._commands.get(name.lower())
        if command is None:
            await io.say(f"Неизвестная команда {name}. Список команд: /help")
            return
        try:
            await command[0](argument.strip(), state, io)
        except WizardCancelled:
            await io.say("Отменено.")
        except ModelRegistryError as e:
            await io.say(f"Ошибка: {e}")

    def current_model(self, state: ChatState) -> str | None:
        if state.model and state.model in self.registry.names():
            return state.model
        return self.registry.default_name

    async def _help(self, argument: str, state: ChatState, io: Prompter) -> None:
        lines = ["Команды:"]
        lines += [f"  {name} — {description}" for name, (_, description) in self._commands.items()]
        await io.say("\n".join(lines))

    async def _config(self, argument: str, state: ChatState, io: Prompter) -> None:
        del state
        parts = argument.split()
        if not parts or parts[0].lower() in {"list", "ls"}:
            await self._config_list(io)
            return
        action = parts[0].lower()
        if action == "get":
            if len(parts) < 2:
                await io.say("Использование: /config get <параметр>")
                return
            await self._config_get(parts[1], io)
            return
        if action == "set":
            if len(parts) < 3:
                await io.say("Использование: /config set <параметр> <значение>")
                return
            await self._config_set(parts[1], " ".join(parts[2:]), io)
            return
        await io.say(
            "Использование: /config [list], /config get <параметр>, "
            "/config set <параметр> <значение>"
        )

    async def _config_list(self, io: Prompter) -> None:
        if self._settings is None:
            await io.say("Настройки недоступны в этом канале.")
            return
        lines = ["Настройки (сохраняются в .env):"]
        for setting in CONFIG_SETTINGS.values():
            value = getattr(self._settings, setting.name, "?")
            suffix = "  (после перезапуска)" if setting.restart else ""
            note = f" — {setting.help}" if setting.help else ""
            lines.append(f"  {setting.name} = {_display(value)}{suffix}{note}")
        lines.append("Изменить: /config set <параметр> <значение>")
        await io.say("\n".join(lines))

    async def _config_get(self, name: str, io: Prompter) -> None:
        setting = CONFIG_SETTINGS.get(name)
        if setting is None or self._settings is None:
            await io.say(_unknown_setting(name))
            return
        value = getattr(self._settings, setting.name)
        suffix = " (после перезапуска)" if setting.restart else ""
        choices = f" Допустимо: {', '.join(setting.choices)}." if setting.choices else ""
        await io.say(f"{setting.name} = {_display(value)}{suffix}.{choices}")

    async def _config_set(self, name: str, value: str, io: Prompter) -> None:
        setting = CONFIG_SETTINGS.get(name)
        if setting is None:
            await io.say(_unknown_setting(name))
            return
        if self._settings is None:
            await io.say("Настройки недоступны в этом канале.")
            return
        parsed, error = _parse_config_value(setting, value)
        if error is not None:
            await io.say(error)
            return
        try:
            write_env_values(self._settings.resolved_env_file(), {setting.name: _env_text(parsed)})
        except ConfigWriteError as exc:
            await io.say(f"Не сохранено: {exc}")
            return
        except OSError:
            await io.say("Не удалось записать .env.")
            return
        setattr(self._settings, setting.name, parsed)
        self._apply_config(setting.name)
        tail = "Применится после перезапуска." if setting.restart else "Применено."
        await io.say(f"{setting.name} = {_display(parsed)}. {tail}")

    def _apply_config(self, name: str) -> None:
        if self._settings is None:
            return
        if name == "log_level":
            logging.root.setLevel(_LEVELS[self._settings.log_level])
            return
        if name == "sandbox_image":
            sandbox = self._runtime.agent.sandbox
            if isinstance(sandbox, DockerSandbox):
                sandbox.image = self._settings.sandbox_image
            return
        if name in {"sandbox_backend", "sandbox_network"}:
            sandbox = build_sandbox(
                self._settings,
                self._settings.resolved_workdir(),
                self._settings.resolved_data_dir(),
            )
            self._runtime.agent.set_sandbox(sandbox)

    async def _skill_help(self, argument: str, state: ChatState, io: Prompter) -> None:
        await io.say(
            "Использование: /skill <имя> [задача]. Для web-research нужен запрос до 400 символов."
        )

    async def _github(self, argument: str, state: ChatState, io: Prompter) -> None:
        if argument.lower() not in {"", "status"}:
            await io.say("Команды GitHub — /github status и /github ask <вопрос>.")
            return
        tools = self._runtime.agent.tools
        if tools.get("github_list_repositories") is None:
            await io.say(
                "Для подключения GitHub укажите ASSISTANT_GITHUB_TOKEN "
                "в локальном .env и перезапустите ассистента."
            )
            return
        mode = (
            "чтение и запись после подтверждения"
            if tools.get("github_create_issue") is not None
            else "чтение"
        )
        if tools.get("github_publish_commit") is not None:
            mode += ", публикация коммитов в новых ветках после подтверждения"
        repository_tool = tools.get("github_create_repository")
        if isinstance(repository_tool, CreateGitHubRepositoryTool):
            mode += ", создание репозиториев после подтверждения"
        if tools.get("github_publish_workflow") is not None:
            mode += ", публикация CI после подтверждения"
        await io.say(
            f"GitHub MCP настроен. Режим — {mode}. Команда запроса — /github ask <вопрос>."
        )

    async def _calendar(self, argument: str, state: ChatState, io: Prompter) -> None:
        calendar = self._runtime.calendar
        if calendar is None:
            await io.say("Инструменты Google Calendar отключены в настройках ассистента.")
            return
        action = argument.lower() or ("connect" if self._local_calendar else "status")
        if action == "status":
            if calendar.client is not None:
                await io.say("Подключение Google Calendar сохранено. Можно запросить расписание.")
            else:
                await io.say("Google Calendar пока не подключён. Введите /calendar в консоли.")
            return
        if action not in {"connect", "disconnect"}:
            await io.say(
                "Команды календаря — /calendar connect, /calendar status, /calendar disconnect, "
                "/calendar ask <вопрос>."
            )
            return
        if not self._local_calendar:
            await io.say(f"Выполните /calendar {action} в консоли на компьютере с ассистентом.")
            return
        if not await self._calendar_idle():
            await io.say("Дождитесь завершения текущих задач и повторите команду.")
            return

        try:
            if action == "connect":
                calendar.check_tool_names()
                client_file = None
                if not has_calendar_client(calendar.settings):
                    await io.say(
                        f"Для личного календаря откройте настройки Google\n{PERSONAL_SETUP}\n"
                        "Выберите Desktop app, скачайте JSON и включите Google Calendar API\n"
                        f"{CALENDAR_API_SETUP}"
                    )
                    path = (await io.ask("Путь к скачанному JSON", secret=True)).strip().strip('"')
                    if not path or path.lower() in {"отмена", "cancel", "/cancel"}:
                        raise WizardCancelled
                    client_file = Path(path)
                await io.say(CONSENT_NOTICE)
                if (
                    await io.ask("Подключить Google Calendar? [да/нет]")
                ).strip().lower() not in YES:
                    raise WizardCancelled
                calendar.settings = await asyncio.to_thread(
                    prepare_calendar_settings, calendar.settings, client_file
                )
                credentials = CalendarCredentials.from_settings(calendar.settings)
                await io.say("Открываю Google. Выберите аккаунт и подтвердите доступ в браузере.")
                refresh_token = await authorize_calendar(credentials)
                if not await self._calendar_idle():
                    raise CalendarError(
                        "Дождитесь завершения текущих задач и повторите подключение."
                    )
                credentials.save(refresh_token)
                calendar.activate(GoogleCalendar(credentials))
                self._runtime.forget_private_history(integration="calendar")
                await io.say("Google Calendar подключён. Попробуйте спросить, что у вас завтра.")
            else:
                if not calendar_token_file(calendar.settings).is_file():
                    await io.say("Google Calendar уже отключён.")
                    return
                if (
                    await io.ask("Отозвать доступ к Google Calendar? [да/нет]")
                ).strip().lower() not in YES:
                    raise WizardCancelled
                if not await self._calendar_idle():
                    raise CalendarError(
                        "Дождитесь завершения текущих задач и повторите отключение."
                    )
                credentials = CalendarCredentials.from_settings(calendar.settings)
                previous = calendar.client
                calendar.deactivate()
                try:
                    await revoke_calendar(credentials)
                finally:
                    if previous is not None and credentials.token_file.is_file():
                        calendar.activate(previous)
                self._runtime.forget_private_history(integration="calendar")
                await io.say("Доступ к Google Calendar отозван.")
        except CalendarError as exc:
            await io.say(str(exc))
        except (OSError, ValueError):
            await io.say("Не удалось применить локальные настройки Google Calendar.")

    async def _calendar_idle(self) -> bool:
        if self._runtime.is_idle():
            return True
        try:
            await asyncio.wait_for(self._runtime.wait_idle(), timeout=2)
        except TimeoutError:
            return False
        return self._runtime.is_idle()

    async def _models(self, argument: str, state: ChatState, io: Prompter) -> None:
        infos = self.registry.profiles()
        if not infos:
            await io.say("Моделей нет. Добавьте: /add_provider")
            return
        current = self.current_model(state)
        lines = ["Модели (→ — модель этого чата, * — по умолчанию):"]
        lines += [_describe(info, current) for info in infos]
        await io.say("\n".join(lines))

    async def _model(self, argument: str, state: ChatState, io: Prompter) -> None:
        if not argument:
            await io.say(f"Модель этого чата: {self.current_model(state) or 'не выбрана'}")
            return
        self.registry.resolve(argument)
        state.model = argument
        await io.say(f"Модель этого чата: {argument}")

    async def _default(self, argument: str, state: ChatState, io: Prompter) -> None:
        if not argument:
            await io.say(f"Модель по умолчанию: {self.registry.default_name or 'не задана'}")
            return
        self.registry.set_default(argument)
        await io.say(f"Модель по умолчанию: {argument}")

    async def _check(self, argument: str, state: ChatState, io: Prompter) -> None:
        target = argument or self.current_model(state)
        if not target:
            await io.say("Укажите модель: /check <имя>")
            return
        info = next((i for i in self.registry.profiles() if i.profile.name == target), None)
        if info is None:
            await io.say(f"Модель '{target}' не найдена. Список: /models")
            return
        await io.say(f"Проверяю {target}…")
        resolved = self.registry.resolve(target)
        report = await check_profile(resolved.client, info.profile)
        await io.say(("✓ " if report.ok else "✗ ") + report.message)

    async def _new(self, argument: str, state: ChatState, io: Prompter) -> None:
        catalog = self._session_catalog()
        if catalog is None:
            # Без каталога сессий сохранять старый чат некуда: очищаем текущий.
            await self._clear_current(state)
            await io.say("История этого чата очищена.")
            return
        index, workdir = catalog
        session_id = index.new_session(workdir)
        state.session_id = session_id
        state.model = None
        state.session_changed = True
        await io.say(f"Начат новый чат {session_id}. Предыдущий сохранён: /chats")

    async def _clear(self, argument: str, state: ChatState, io: Prompter) -> None:
        await self._clear_current(state)
        await io.say("История этого чата очищена.")

    async def _clear_current(self, state: ChatState) -> None:
        await self._runtime.sessions.clear(state.session_id)
        self._runtime.forget_private_history(session_id=state.session_id)
        self._runtime.agent.context.forget(state.session_id)

    async def _chats(self, argument: str, state: ChatState, io: Prompter) -> None:
        catalog = self._session_catalog()
        if catalog is None:
            await io.say("Список чатов недоступен: не подключён каталог сессий.")
            return
        index, workdir = catalog
        entries = index.entries(workdir)
        if not entries:
            await io.say("Сохранённых чатов пока нет. Напишите сообщение, чтобы начать первый.")
            return

        target = argument.strip().lstrip("#")
        if not target:
            lines = ["Чаты этого каталога (созданные позже выше):"]
            for number, entry in enumerate(entries, 1):
                marker = "*" if entry.id == state.session_id else " "
                title = entry.title or "(без сообщений)"
                updated = entry.updated[:16].replace("T", " ")
                model = entry.model or "-"
                lines.append(f" {marker}{number:>2}. {entry.id}  {updated}  {model:<14}  {title}")
            lines.append("Переключиться: /chats <номер или ID>")
            await io.say("\n".join(lines))
            return

        entry = next((item for item in entries if item.id == target), None)
        if entry is None and target.isdigit():
            number = int(target)
            if 1 <= number <= len(entries):
                entry = entries[number - 1]
        if entry is None:
            await io.say(f"Чат '{target}' не найден. Список: /chats")
            return
        if entry.id == state.session_id:
            await io.say("Этот чат уже открыт.")
            return

        history = await self._runtime.load_history(entry.id)
        state.session_id = entry.id
        state.model = entry.model if entry.model in self.registry.names() else None
        state.session_changed = True
        index.record(entry.id, workdir)
        title = entry.title or "(без сообщений)"
        await io.say(f"Открыт чат {entry.id}: {title}. Сообщений в истории: {len(history)}.")

    def _session_catalog(self) -> tuple[SessionIndex, str] | None:
        index = self._session_index
        workdir = self._workdir
        if index is None and self._settings is not None:
            index = SessionIndex(self._settings.resolved_data_dir() / "sessions_index.json")
        if workdir is None and self._settings is not None:
            workdir = self._settings.resolved_workdir()
        if index is None or workdir is None:
            return None
        return index, str(workdir)

    async def _logs(self, argument: str, state: ChatState, io: Prompter) -> None:
        level_map: dict[str, int] = {
            "debug": logging.DEBUG,
            "info": logging.INFO,
            "warning": logging.WARNING,
            "error": logging.ERROR,
            "critical": logging.CRITICAL,
        }
        if not argument:
            current = logging.getLevelName(logging.root.level)
            await io.say(f"Текущий уровень логирования: {current.lower()}")
            return
        level_name = argument.lower()
        level = level_map.get(level_name)
        if level is None:
            available = ", ".join(level_map.keys())
            await io.say(f"Неизвестный уровень '{argument}'. Доступные: {available}")
            return
        logging.root.setLevel(level)
        await io.say(f"Уровень логирования изменён на {level_name.lower()}")

    async def _show(self, argument: str, state: ChatState, io: Prompter) -> None:
        parts = argument.lower().split()
        if not parts:
            await io.say(state.outputs.describe())
            return
        if len(parts) > 2:
            await io.say("Использование: /show [категория] [on|off]")
            return
        enabled = parse_switch(parts[1]) if len(parts) == 2 else None
        if len(parts) == 2 and enabled is None:
            await io.say(f"Некорректное значение '{parts[1]}'. Используй on или off.")
            return
        if parts[0] == "all":
            if enabled is None:
                await io.say("Укажи on или off: /show all off")
                return
            state.outputs.set_all(enabled)
            await io.say(f"Все системные выводы: {'включены' if enabled else 'выключены'}.")
            return
        try:
            category = OutputCategory(parts[0])
        except ValueError:
            names = ", ".join(item.value for item in OutputCategory)
            await io.say(f"Неизвестная категория '{parts[0]}'. Категории: {names}")
            return
        if enabled is None:
            enabled = state.outputs.toggle(category)
        else:
            state.outputs.set(category, enabled)
        await io.say(f"{category.value}: {'включено' if enabled else 'выключено'}.")

    async def _usage(self, argument: str, state: ChatState, io: Prompter) -> None:
        del state
        store = get_usage_store()
        if store is None:
            await io.say("Локальный учёт токенов не подключён.")
            return
        period = argument.lower() or "today"
        days = 7 if period in {"7d", "week", "неделя"} else 1
        now = datetime.now(UTC)
        since = (now - timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)
        totals = store.totals_since(since)
        if not totals.events:
            await io.say(f"За период {period} записей о токенах нет.")
            return
        lines = [
            f"Токены за {period}: {totals.tokens} "
            f"(input {totals.input_tokens}, output {totals.output_tokens}, "
            f"cache {totals.cached_tokens}; {totals.events} запросов)",
            f"Стоимость за {period}: {format_cost_usd(totals.cost_usd)} (оценка по тарифам шлюза)",
        ]
        by_model = store.cost_by_model_since(since)
        if by_model:
            parts = ", ".join(f"{model} {format_cost_usd(cost)}" for model, cost in by_model)
            lines.append(f"По моделям: {parts}")
        by_purpose = store.tokens_by_purpose_since(since)
        if by_purpose:
            parts = ", ".join(f"{name} {tokens}" for name, tokens in sorted(by_purpose.items()))
            lines.append(f"По назначению: {parts}")
        top = store.top_tasks_since(since)
        if top:
            tasks = ", ".join(f"{task_id} {tokens}" for task_id, tokens in top)
            lines.append(f"Задачи с наибольшим расходом токенов: {tasks}")
        await io.say("\n".join(lines))

    async def _sandbox(self, argument: str, state: ChatState, io: Prompter) -> None:
        if argument.startswith("check"):
            await self._sandbox_check(argument.partition(" ")[2].strip(), io)
            return
        if argument == "suggest":
            await self._sandbox_suggest(io)
            return
        keyword = argument.strip().lower()
        if keyword in {"docker", "local"} and self._settings is not None:
            await self._config_set("sandbox_backend", keyword, io)
            if keyword == "docker":
                await io.say(
                    "Проверьте, что Docker установлен, а в образе есть нужные инструменты: "
                    "/sandbox check."
                )
            return
        sandbox = self._runtime.agent.sandbox
        if isinstance(sandbox, DockerSandbox):
            if not argument:
                await io.say(f"Песочница: Docker. Образ: {sandbox.image}")
                return
            image = argument.strip()
            if not _valid_image(image):
                await io.say("Некорректное имя образа. Пример: python:3.12-slim")
                return
            sandbox.image = image
            await io.say(
                f"Образ песочницы: {image}. Действует до перезапуска; "
                "для постоянного значения задайте ASSISTANT_SANDBOX_IMAGE в .env."
            )
            return
        await io.say("Песочница: local (команды на хосте). Изолировать в Docker: /sandbox docker.")

    async def _sandbox_suggest(self, io: Prompter) -> None:
        sandbox = self._runtime.agent.sandbox
        if not isinstance(sandbox, DockerSandbox):
            await io.say(
                "Песочница local: образ не нужен. Задайте ASSISTANT_SANDBOX_BACKEND=docker."
            )
            return
        await io.say("Определяю подходящий образ по структуре проекта…")
        try:
            resolved = self.registry.resolve()
            response = await resolved.client.complete(
                [
                    Message.system(
                        "Ты определяешь подходящий Docker-образ для проекта по его структуре."
                    ),
                    Message.user(
                        f"{_project_fingerprint(sandbox.workdir)}\n\n"
                        "Предложи официальный Docker-образ (формат: имя:тег) для запуска команд "
                        "этого проекта в изолированной песочнице. Ответь одной строкой — только "
                        "именем образа, без пояснений и оформления."
                    ),
                ],
                [],
                resolved.settings,
            )
        except Exception as e:
            await io.say(f"Не удалось определить образ: {e}")
            return
        image = _extract_image(response.message.content)
        if not image:
            await io.say("Модель не вернула имя образа.")
            return
        sandbox.image = image
        await io.say(f"Предложен образ: {image}. Проверьте: /sandbox check")

    async def _sandbox_check(self, image: str, io: Prompter) -> None:
        sandbox = self._runtime.agent.sandbox
        target = image or (sandbox.image if isinstance(sandbox, DockerSandbox) else "")
        if not target:
            await io.say("Песочница local: образа нет. Задайте ASSISTANT_SANDBOX_BACKEND=docker.")
            return
        await io.say(f"Проверяю образ {target}…")
        try:
            inspect = await asyncio.create_subprocess_exec(
                "docker",
                "image",
                "inspect",
                target,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except FileNotFoundError:
            await io.say("Docker не найден в PATH.")
            return
        if await inspect.wait() == 0:
            await io.say(f"✓ Образ {target} есть локально.")
            return
        try:
            pull = await asyncio.create_subprocess_exec(
                "docker",
                "pull",
                target,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except FileNotFoundError:
            await io.say("Docker не найден в PATH.")
            return
        out, _ = await pull.communicate()
        if pull.returncode == 0:
            await io.say(f"✓ Образ {target} скачан.")
            return
        lines = out.decode("utf-8", errors="replace").strip().splitlines()
        detail = lines[-1] if lines else ""
        await io.say(f"✗ Не удалось получить образ {target}. {detail}".strip())

    async def _remove_provider(self, argument: str, state: ChatState, io: Prompter) -> None:
        name = argument or await io.ask("Какую модель удалить?")
        answer = await io.ask(f"Удалить модель '{name}'? [y/N]")
        if answer.strip().lower() not in YES:
            raise WizardCancelled
        self.registry.remove(name)
        if state.model == name:
            state.model = None
        await io.say(f"Модель '{name}' удалена.")

    async def _add_provider(self, argument: str, state: ChatState, io: Prompter) -> None:
        if not self.registry.can_add:
            await io.say("Добавление моделей недоступно: хранилище профилей не подключено.")
            return
        gateway = self.registry.gateway
        if gateway is None:
            await io.say("LLM-шлюз не настроен. Задайте ASSISTANT_GATEWAY_BASE_URL в .env.")
            return
        gateway_url = gateway.base_url
        await io.say(
            "Добавление алиаса LLM-шлюза. Алиас должен быть описан в litellm_config.yaml. "
            "Пустой ответ — значение в скобках, «отмена» — выйти."
        )
        existing = set(self.registry.names())

        def check_name(value: str) -> str | None:
            if value in existing:
                return f"Имя '{value}' уже занято"
            return _field_error("name", value)

        name = await _ask_valid(io, "Короткое имя модели (например, deepseek)", check_name)
        await io.say(f"Все запросы пойдут через шлюз {gateway_url}; адрес вводить не нужно.")
        model = await _ask_valid(
            io,
            "Алиас модели в шлюзе (например, qwen3:14b или deepseek-flash)",
            lambda value: None if value else "Алиас не может быть пустым",
        )
        window = await _ask_valid(
            io,
            "Размер окна контекста в токенах (смотрите в документации модели)",
            _check_window,
            default=str(DEFAULT_CONTEXT_WINDOW),
        )

        profile = ModelProfile.model_validate(
            {
                "name": name,
                "model": model,
                "context_window": int(window),
                "api_key_env": "LITELLM_API_KEY",
            }
        )
        await io.say("Проверяю: отправляю тестовый запрос с вызовом инструмента…")
        report = await self.registry.add(profile, None)
        if not report.ok:
            await io.say(f"✗ Модель не добавлена. {report.message}")
            return
        await io.say(f"✓ Модель '{name}' добавлена. {report.message}")
        answer = await io.ask("Переключить этот чат на неё? [Y/n]")
        if answer.strip().lower() in {"", *YES}:
            state.model = name
            await io.say(f"Модель этого чата: {name}")


async def _ask_valid(
    io: Prompter,
    question: str,
    validate: Callable[[str], str | None],
    default: str | None = None,
) -> str:
    for _ in range(MAX_ATTEMPTS):
        value = (await io.ask(question, default=default)).strip()
        if value.lower() in {"отмена", "cancel", "/cancel"}:
            raise WizardCancelled
        if not value and default is not None:
            value = default
        error = validate(value)
        if error is None:
            return value
        await io.say(error)
    raise WizardCancelled


def _field_error(field: str, value: str) -> str | None:
    probe = {"name": "probe", "base_url": "http://probe", "model": "probe"}
    probe[field] = value
    try:
        ModelProfile.model_validate(probe)
    except ValidationError as e:
        return "; ".join(str(err["msg"]).removeprefix("Value error, ") for err in e.errors())
    return None


def _check_window(value: str) -> str | None:
    if not value.isdigit() or int(value) < 1024:
        return "Нужно целое число не меньше 1024"
    return None


def _valid_image(image: str) -> bool:
    return bool(image) and not any(char.isspace() for char in image)


def _parse_config_value(setting: ConfigSetting, value: str) -> tuple[object, str | None]:
    text = value.strip()
    if setting.kind == "choice":
        choice = text.lower()
        if choice not in setting.choices:
            options = ", ".join(setting.choices)
            return None, f"Недопустимое значение '{value}'. Варианты: {options}."
        return choice, None
    if setting.kind == "bool":
        lowered = text.lower()
        if lowered in _TRUE:
            return True, None
        if lowered in _FALSE:
            return False, None
        return None, "Ожидается true/false (или on/off)."
    if setting.kind == "int":
        try:
            return int(text), None
        except ValueError:
            return None, "Ожидается целое число."
    if setting.kind == "float":
        try:
            return float(text), None
        except ValueError:
            return None, "Ожидается число."
    if not text:
        return None, "Значение не может быть пустым."
    return text, None


def _env_text(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _display(value: object) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value)


def _unknown_setting(name: str) -> str:
    names = ", ".join(CONFIG_SETTINGS)
    return f"Неизвестный параметр '{name}'. Доступные: {names}."


def _project_fingerprint(workdir: Path) -> str:
    lines = ["Корень проекта:"]
    try:
        entries = sorted(workdir.iterdir())
    except OSError:
        entries = []
    for entry in entries:
        lines.append(f"- {entry.name}{'/' if entry.is_dir() else ''}")
    for name in ("pyproject.toml", "package.json", "go.mod", "Cargo.toml", "requirements.txt"):
        path = workdir / name
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="replace")
            head = "\n".join(content.splitlines()[:15])
            lines.append(f"\n{name}:\n{head}")
    return "\n".join(lines)


def _extract_image(text: str) -> str:
    for line in text.splitlines():
        candidate = line.strip().strip("`").strip()
        if candidate:
            return candidate
    return ""


def _describe(info: ProfileInfo, current: str | None) -> str:
    p = info.profile
    marks = ("→" if p.name == current else " ") + ("*" if info.is_default else " ")
    source = "models.toml" if info.source == "file" else "добавлена"
    key = info.masked_key or "без ключа"
    if not info.has_key and p.api_key_env:
        key = f"нет ключа: задайте {p.api_key_env}"
    return (
        f"{marks} {p.name}: {p.model} @ {p.base_url} | окно {p.context_window} | {source} | {key}"
    )
