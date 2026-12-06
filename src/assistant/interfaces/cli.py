from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from aiogram import Bot

from assistant.app import Plugins, build_runtime
from assistant.app.asyncio_errors import install_transport_reset_filter
from assistant.config import Settings
from assistant.core.contracts import (
    AgentEvent,
    ApprovalResolved,
    ContextCompacted,
    Decision,
    InjectionDetected,
    LLMResponded,
    Message,
    RiskLevel,
    RunFailed,
    RunFinished,
    RunStarted,
    Task,
    TaskPaused,
    TaskQueued,
    TaskResumed,
    ToolCall,
    ToolCallFinished,
    ToolCallStarted,
)
from assistant.core.runtime import AgentRuntime
from assistant.core.security import describe_codes
from assistant.first_run import ensure_user_config
from assistant.harness.session_index import SessionIndex
from assistant.interfaces.approval_prompt import format_approval
from assistant.interfaces.commands import ChatState, CommandHandler
from assistant.interfaces.display import OutputCategory, OutputFilter
from assistant.interfaces.marketplace_links import marketplace_link_label, marketplace_links
from assistant.interfaces.telegram import TelegramInterface, send_text
from assistant.interfaces.welcome import prompt_text, render_welcome
from assistant.observability import configure_logging, set_interface
from assistant.observability.cost import format_cost_usd
from assistant.reminders import Channel, ReminderDelivery
from assistant.tools_builtin.reminders import CreateReminderTool

CLI_SESSION_ID = "console"
YES = {"y", "yes", "д", "да"}


@dataclass
class CliOptions:
    new: bool = False
    resume: str | None = None
    list: bool = False


def parse_cli_args(argv: Sequence[str]) -> CliOptions:
    parser = argparse.ArgumentParser(
        prog="assistant",
        description="Персональный ИИ-ассистент: интерактивный чат с текущим каталогом.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "-c",
        "--continue",
        dest="continue_",
        action="store_true",
        help="продолжить последнюю сессию этого каталога (поведение по умолчанию)",
    )
    group.add_argument("-n", "--new", action="store_true", help="начать новую сессию")
    group.add_argument("-r", "--resume", metavar="ID", help="продолжить сессию с указанным ID")
    group.add_argument("-l", "--list", action="store_true", help="показать сессии каталога и выйти")
    args = parser.parse_args(list(argv))
    return CliOptions(new=bool(args.new), resume=args.resume, list=bool(args.list))


def resolve_session(
    index: SessionIndex,
    workdir: str,
    options: CliOptions,
    *,
    legacy_available: bool = False,
) -> str:
    if options.new:
        return index.new_session(workdir)
    if options.resume is not None:
        return options.resume
    latest = index.latest(workdir)
    if latest is not None:
        return latest.id
    if legacy_available:
        return CLI_SESSION_ID
    return index.new_session(workdir)


async def _prepare_session(
    index: SessionIndex, runtime: AgentRuntime, workdir: Path, options: CliOptions
) -> str:
    workdir_text = str(workdir)
    legacy_available = False
    if not options.new and options.resume is None and index.empty():
        legacy_available = bool(await runtime.load_history(CLI_SESSION_ID))
    session_id = resolve_session(index, workdir_text, options, legacy_available=legacy_available)
    index.record(session_id, workdir_text)
    return session_id


def _print_sessions(index: SessionIndex, workdir: Path) -> None:
    entries = index.entries(str(workdir))
    if not entries:
        print("Сессий для этого каталога пока нет. Запустите assistant, чтобы начать.")
        return
    print(f"Сессии для {workdir} (созданные позже выше):")
    for entry in entries:
        title = entry.title or "(без сообщений)"
        model = entry.model or "-"
        print(f"  {entry.id}  {entry.updated[:19]}  {model:<14}  {title}")
    print("Продолжить: assistant --resume <id>")


def _duration_label(name: str, duration_ms: int | None) -> str:
    """Добавить к имени блока длительность справа, если она известна."""
    return f"{name} · {duration_ms} мс" if duration_ms is not None else name


def _lines(name: str, text: str, duration_ms: int | None = None) -> list[str]:
    """Многострочное событие в рамках: [имя] ... [/имя]."""
    label = _duration_label(name, duration_ms)
    lines = [f"[{label}]"]
    lines.extend(f"  {line}" if line else "" for line in text.rstrip("\n").splitlines())
    lines.append(f"[/{label}]")
    return lines


def _cost_suffix(cost_usd: float) -> str:
    return f", {format_cost_usd(cost_usd)}" if cost_usd > 0 else ""


def _call_text(call: ToolCall) -> str:
    text = f"{call.name}({json.dumps(call.arguments, ensure_ascii=False)})"
    if call.invalid_arguments:
        text += f"\nневерные аргументы: {call.invalid_arguments}"
    return text


class ConsoleRenderer:
    """Выводит события агента, фильтруя системные блоки по категориям."""

    def __init__(
        self,
        outputs: OutputFilter | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.outputs = outputs or OutputFilter()
        self._settings = settings
        self._prompt_shown: str | None = None
        self._prompt_was_visible = self.outputs.enabled(OutputCategory.PROMPT)

    def _show_prompt(self, text: str) -> None:
        """Полный промпт один раз за сессию; при изменении — короткая пометка."""
        visible = self.outputs.enabled(OutputCategory.PROMPT)
        if not visible:
            self._prompt_was_visible = False
            return
        if not self._prompt_was_visible or self._prompt_shown is None:
            self.block("системный промпт", text, OutputCategory.PROMPT)
        elif text != self._prompt_shown:
            self.tag(
                "системный промпт",
                f"изменён ({len(self._prompt_shown)}→{len(text)} символов)",
                OutputCategory.PROMPT,
            )
        self._prompt_shown = text
        self._prompt_was_visible = True

    def tag(
        self,
        name: str,
        text: str,
        category: OutputCategory,
        *,
        duration_ms: int | None = None,
    ) -> None:
        if self.outputs.enabled(category):
            print(f"[{_duration_label(name, duration_ms)}] {text}")

    def block(
        self,
        name: str,
        text: str,
        category: OutputCategory,
        *,
        duration_ms: int | None = None,
    ) -> None:
        if self.outputs.enabled(category):
            print("\n".join(_lines(name, text, duration_ms)))

    def welcome(
        self,
        *,
        model: str,
        session: str,
        workdir: Path | None,
        history: int,
    ) -> None:
        project = workdir.name if workdir is not None else Path.cwd().name
        accent = self._settings.ui_color if self._settings is not None else None
        print(
            render_welcome(
                project=project,
                model=model,
                session=session,
                history=history,
                accent=accent,
            )
        )
        print()

    def show_history(self, history: Sequence[Message]) -> None:
        """Показать всё, что было и будет отправлено модели как история чата."""
        if not history or not self.outputs.enabled(OutputCategory.HISTORY):
            return
        lines: list[str] = []
        for message in history:
            if message.role == "user":
                lines.append(f"Вы: {message.content}")
            elif message.role == "assistant":
                if message.content:
                    lines.append(f"Ассистент: {message.content}")
                for call in message.tool_calls:
                    lines.append(f"[вызов инструмента] {_call_text(call)}")
            elif message.role == "tool":
                lines.extend(_lines("результат инструмента", message.content))
            elif message.role == "system":
                lines.extend(_lines("системный промпт", message.content))
        print("\n".join(_lines("история чата", "\n".join(lines))))

    def show(self, event: AgentEvent) -> None:
        match event:
            case TaskQueued():
                self.tag(
                    "очередь",
                    f"задача поставлена, позиция {event.position}",
                    OutputCategory.RUNTIME,
                )
            case TaskPaused():
                self.tag("пауза", event.reason, OutputCategory.RUNTIME)
            case TaskResumed():
                self.tag("очередь", "задача возобновлена", OutputCategory.RUNTIME)
            case RunStarted():
                if event.model:
                    self.tag("модель", event.model, OutputCategory.MODEL)
                if event.system_prompt:
                    self._show_prompt(event.system_prompt)
                if event.memory_context:
                    self.block("память", event.memory_context, OutputCategory.MEMORY)
            case LLMResponded():
                self.tag(
                    "шаг",
                    f"{event.step}: {event.usage.input_tokens}→{event.usage.output_tokens} ток."
                    f"{_cost_suffix(event.usage.cost_usd)}",
                    OutputCategory.STEPS,
                    duration_ms=event.duration_ms,
                )
                if event.content and event.tool_calls:
                    print(f"\nАссистент (шаг {event.step}): {event.content}")
            case ContextCompacted() if event.method == "summary":
                self.tag(
                    "контекст",
                    f"пересказ: {event.summarized_messages} сообщений → сводка, "
                    f"~{event.tokens_before}→~{event.tokens_after} ток., "
                    f"пересказ стоил {event.usage.total_tokens} ток."
                    f"{_cost_suffix(event.usage.cost_usd)}",
                    OutputCategory.CONTEXT,
                )
            case ContextCompacted():
                self.tag(
                    "контекст",
                    f"сжатие обрезкой: ~{event.tokens_before}→~{event.tokens_after} ток., "
                    f"сокращено результатов: {event.compacted_results}, "
                    f"убрано старых сообщений: {event.dropped_messages}",
                    OutputCategory.CONTEXT,
                )
            case ApprovalResolved():
                verdict = (
                    "разрешено" if event.approved else f"отклонено: {event.reason or 'без причины'}"
                )
                self.tag(
                    "подтверждение",
                    f"{event.call.name}, {event.decided_by}: {verdict}",
                    OutputCategory.APPROVAL,
                )
            case InjectionDetected():
                labels = describe_codes(event.reasons) or "подозрительные указания"
                where = f"инструмент {event.tool}" if event.tool else event.origin
                self.tag(
                    "защита",
                    f"{where}: обнаружена попытка внедрения инструкций ({labels}). "
                    "Вывод помечен как недоверенные данные.",
                    OutputCategory.SECURITY,
                )
            case ToolCallStarted() if event.call.name != CreateReminderTool.name:
                self.block("вызов инструмента", _call_text(event.call), OutputCategory.TOOLS)
            case ToolCallFinished() if (
                event.call.name == CreateReminderTool.name and not event.result.is_error
            ):
                pass  # Успешное создание отображается в ответе ассистента.
            case ToolCallFinished():
                status = "ошибка" if event.result.is_error else "ок"
                self.block(
                    "результат инструмента",
                    f"{_call_text(event.call)}\nстатус: {status}\n{event.result.content}",
                    OutputCategory.TOOLS,
                    duration_ms=event.duration_ms,
                )
            case RunFinished():
                note = (
                    ""
                    if event.stop_reason == "completed"
                    else f" (остановлен: {event.stop_reason})"
                )
                print(f"\nАссистент{note}: {event.answer}")
                for link in marketplace_links(event.new_messages):
                    print(f"{marketplace_link_label(link)}\n{link.url}")
                self.tag(
                    "итог",
                    f"шагов: {event.steps}, токенов: {event.usage.total_tokens}"
                    f"{_cost_suffix(event.usage.cost_usd)}",
                    OutputCategory.SUMMARY,
                )
            case RunFailed():
                self.block("ошибка", event.error, OutputCategory.ERRORS)
            case _:
                pass


def show(event: AgentEvent) -> None:
    ConsoleRenderer().show(event)


def show_history(history: Sequence[Message]) -> None:
    ConsoleRenderer().show_history(history)


class ConsolePrompter:
    async def say(self, text: str) -> None:
        print(text)

    async def ask(self, question: str, *, secret: bool = False, default: str | None = None) -> str:
        suffix = f" [{default}]" if default and not secret else ""
        prompt = f"{question}{suffix}: "
        if secret:
            return await asyncio.to_thread(getpass.getpass, prompt)
        return await asyncio.to_thread(input, prompt)


class ConsoleApprovalHandler:
    async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
        print("\n".join(_lines("подтверждение", format_approval(task, call, risk))), flush=True)
        answer = await asyncio.to_thread(
            input, "Разрешить это действие? [y/да — разрешить, Enter или причина — отклонить]: "
        )
        if answer.strip().lower() in YES:
            return Decision.approve()
        return Decision.deny(answer.strip())


async def run_cli(settings: Settings, options: CliOptions) -> None:
    install_transport_reset_filter()
    set_interface("cli")
    workdir = settings.resolved_workdir()
    index = SessionIndex(settings.resolved_data_dir() / "sessions_index.json")
    if options.list:
        _print_sessions(index, workdir)
        return
    console_approval = ConsoleApprovalHandler()
    deliveries: dict[Channel, ReminderDelivery] = {
        "console": ReminderDelivery("console", show_reminder)
    }
    secret = settings.telegram_bot_token
    token = secret.get_secret_value().strip() if secret is not None else ""
    if token:
        owner_id = settings.telegram_owner_id
        if owner_id is None or owner_id <= 0:
            raise SystemExit("Укажи числовой ASSISTANT_TELEGRAM_OWNER_ID в .env.")
        async with Bot(token) as bot:

            async def notify_telegram(text: str) -> None:
                await send_text(bot, owner_id, text)

            deliveries["telegram"] = ReminderDelivery(f"telegram:{owner_id}", notify_telegram)
            telegram = TelegramInterface(
                bot, owner_id, console_approval, settings=settings, session_index=index
            )
            runtime = await build_runtime(
                settings, Plugins(owner_approval=telegram, reminder_deliveries=deliveries)
            )
            session_id = await _prepare_session(index, runtime, workdir, options)
            state = ChatState(session_id=session_id)
            async with runtime, telegram.polling(runtime, session_id, state=state):
                await console_loop(runtime, session_id, index, workdir, settings, state=state)
        return

    runtime = await build_runtime(
        settings, Plugins(owner_approval=console_approval, reminder_deliveries=deliveries)
    )
    session_id = await _prepare_session(index, runtime, workdir, options)
    async with runtime:
        await console_loop(runtime, session_id, index, workdir, settings)


async def show_reminder(text: str) -> None:
    safe_text = "".join(char for char in text if char.isprintable() or char == "\n")
    await asyncio.to_thread(print, f"\n{safe_text}\n", flush=True)


async def console_loop(
    runtime: AgentRuntime,
    session_id: str = CLI_SESSION_ID,
    index: SessionIndex | None = None,
    workdir: Path | None = None,
    settings: Settings | None = None,
    state: ChatState | None = None,
) -> None:
    commands = CommandHandler(runtime, settings=settings, session_index=index, workdir=workdir)
    io = ConsolePrompter()
    if state is None:
        state = ChatState(session_id=session_id)
    if state.model is None and index is not None:
        entry = index.get(state.session_id)
        if entry is not None and entry.model and entry.model in commands.registry.names():
            state.model = entry.model
    renderer = ConsoleRenderer(state.outputs, settings=settings)

    def persist_model() -> None:
        if index is None or workdir is None:
            return
        entry = index.get(state.session_id)
        current = entry.model if entry is not None else None
        if state.model != current:
            index.set_model(state.session_id, str(workdir), state.model)

    history = await runtime.load_history(state.session_id)
    renderer.welcome(
        model=commands.current_model(state) or "не настроена",
        session=state.session_id,
        workdir=workdir,
        history=len(history),
    )
    renderer.show_history(history)

    while True:
        text = (
            await asyncio.to_thread(
                input,
                prompt_text(settings.ui_color if settings is not None else None),
            )
        ).strip()
        if not text:
            continue
        if text == "/exit":
            break
        if CommandHandler.is_command(text):
            await commands.handle(text, state, io)
            persist_model()
            if state.session_changed:
                state.session_changed = False
                switched = await runtime.load_history(state.session_id)
                renderer.show_history(switched)
            print()
            continue

        task = Task(text=text, session_id=state.session_id, model=state.model)
        if index is not None and workdir is not None:
            index.record(state.session_id, str(workdir), title=text)
        handle = await runtime.submit(task)
        async for event in handle.events():
            renderer.show(event)
        print()


def main() -> None:
    options = parse_cli_args(sys.argv[1:])
    ensure_user_config(Settings.config_dir_path())
    settings = Settings.load(Settings.discover_env_file())
    configure_logging(settings)
    try:
        asyncio.run(run_cli(settings, options))
    except (KeyboardInterrupt, EOFError):
        print()
