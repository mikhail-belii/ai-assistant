from __future__ import annotations

import asyncio
import getpass
import json
from collections.abc import Sequence
from pathlib import Path

from aiogram import Bot

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import (
    AgentEvent,
    ApprovalResolved,
    ContextCompacted,
    Decision,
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
from assistant.interfaces.approval_prompt import format_approval
from assistant.interfaces.commands import ChatState, CommandHandler
from assistant.interfaces.display import OutputCategory, OutputFilter
from assistant.interfaces.telegram import TelegramInterface, send_text
from assistant.observability import configure_logging, set_interface
from assistant.reminders import Channel, ReminderDelivery
from assistant.tools_builtin.reminders import CreateReminderTool

CLI_SESSION_ID = "console"
YES = {"y", "yes", "д", "да"}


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


def _call_text(call: ToolCall) -> str:
    text = f"{call.name}({json.dumps(call.arguments, ensure_ascii=False)})"
    if call.invalid_arguments:
        text += f"\nневерные аргументы: {call.invalid_arguments}"
    return text


class ConsoleRenderer:
    """Выводит события агента, фильтруя системные блоки по категориям."""

    def __init__(self, outputs: OutputFilter | None = None) -> None:
        self.outputs = outputs or OutputFilter()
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

    def startup(self, model: str, history_count: int) -> None:
        self.tag("модель", model, OutputCategory.MODEL)
        self.tag("история чата", f"{history_count} сообщений", OutputCategory.HISTORY)
        self.tag("команды", "/help. Выход: /exit.", OutputCategory.RUNTIME)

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
                    f"{event.step}: {event.usage.input_tokens}→{event.usage.output_tokens} ток.",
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
                    f"пересказ стоил {event.usage.total_tokens} ток.",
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
                self.tag(
                    "итог",
                    f"шагов: {event.steps}, токенов: {event.usage.total_tokens}",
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


async def run_cli(env_file: Path = Path(".env")) -> None:
    settings = Settings.load(env_file)
    set_interface("cli")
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
            telegram = TelegramInterface(bot, owner_id, console_approval)
            runtime = await build_runtime(
                settings, Plugins(owner_approval=telegram, reminder_deliveries=deliveries)
            )
            async with runtime, telegram.polling(runtime, CLI_SESSION_ID):
                await console_loop(runtime)
        return

    runtime = await build_runtime(
        settings, Plugins(owner_approval=console_approval, reminder_deliveries=deliveries)
    )
    async with runtime:
        await console_loop(runtime)


async def show_reminder(text: str) -> None:
    safe_text = "".join(char for char in text if char.isprintable() or char == "\n")
    await asyncio.to_thread(print, f"\n{safe_text}\n", flush=True)


async def console_loop(runtime: AgentRuntime) -> None:
    commands = CommandHandler(runtime)
    io = ConsolePrompter()
    state = ChatState(session_id=CLI_SESSION_ID)
    renderer = ConsoleRenderer(state.outputs)

    history = await runtime.sessions.load(state.session_id)
    renderer.startup(commands.current_model(state) or "не настроена", len(history))
    renderer.show_history(history)
    print()

    while True:
        text = (await asyncio.to_thread(input, "Вы: ")).strip()
        if not text:
            continue
        if text == "/exit":
            break
        if CommandHandler.is_command(text):
            await commands.handle(text, state, io)
            print()
            continue

        task = Task(text=text, session_id=state.session_id, model=state.model)
        handle = await runtime.submit(task)
        async for event in handle.events():
            renderer.show(event)
        print()


def main() -> None:
    configure_logging(Settings.load())
    try:
        asyncio.run(run_cli())
    except (KeyboardInterrupt, EOFError):
        print()
