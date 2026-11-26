from __future__ import annotations

import asyncio
import getpass
import json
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
    RiskLevel,
    RunFailed,
    RunFinished,
    RunStarted,
    Task,
    ToolCall,
    ToolCallFinished,
)
from assistant.core.runtime import AgentRuntime
from assistant.interfaces.commands import ChatState, CommandHandler
from assistant.interfaces.telegram import TelegramInterface
from assistant.observability import configure_logging, set_interface
from assistant.tools_builtin.web_safety import WEB_TOOLS

CLI_SESSION_ID = "console"
YES = {"y", "yes", "д", "да"}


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
        args = json.dumps(call.arguments, ensure_ascii=False)
        print(f"\n  ⚠ Агент предлагает: {call.name}({args}) [риск: {risk}]")
        answer = await asyncio.to_thread(input, "  Разрешить? [y — да / иначе причина отказа]: ")
        if answer.strip().lower() in YES:
            return Decision.approve()
        return Decision.deny(answer.strip())


def show(event: AgentEvent) -> None:
    match event:
        case RunStarted() if event.model:
            print(f"  [модель: {event.model}]")
        case LLMResponded():
            print(
                f"  [шаг {event.step}] {event.usage.input_tokens}→{event.usage.output_tokens} ток."
            )
        case ContextCompacted() if event.method == "summary":
            print(
                f"  [контекст пересказан: {event.summarized_messages} сообщений → сводка, "
                f"~{event.tokens_before}→~{event.tokens_after} ток., "
                f"пересказ стоил {event.usage.total_tokens} ток.]"
            )
        case ContextCompacted():
            print(
                f"  [контекст сжат обрезкой: ~{event.tokens_before}→~{event.tokens_after} ток., "
                f"сокращено результатов: {event.compacted_results}, "
                f"убрано старых сообщений: {event.dropped_messages}]"
            )
        case ApprovalResolved() if not event.approved:
            print(f"  ✗ отклонено ({event.decided_by}): {event.reason or 'без причины'}")
        case ToolCallFinished():
            mark = "ошибка" if event.result.is_error else "ок"
            if event.call.name in WEB_TOOLS:
                print(f"  → {event.call.name}: {mark}, {event.duration_ms} мс")
            else:
                preview = event.result.content[:120].replace("\n", " | ")
                print(f"  → {event.call.name}({event.call.arguments})")
                print(f"    ← [{mark}, {event.duration_ms} мс] {preview}")
        case RunFinished():
            note = "" if event.stop_reason == "completed" else f" (остановлен: {event.stop_reason})"
            print(f"\nАссистент{note}: {event.answer}")
            print(f"  [шагов: {event.steps}, токенов: {event.usage.total_tokens}]")
        case RunFailed():
            print(f"\nОшибка: {event.error}")
        case _:
            pass


async def run_cli(env_file: Path = Path(".env")) -> None:
    settings = Settings.load(env_file)
    set_interface("cli")
    console_approval = ConsoleApprovalHandler()
    secret = settings.telegram_bot_token
    token = secret.get_secret_value().strip() if secret is not None else ""
    if token:
        if settings.telegram_owner_id is None or settings.telegram_owner_id <= 0:
            raise SystemExit("Укажи числовой ASSISTANT_TELEGRAM_OWNER_ID в .env.")
        async with Bot(token) as bot:
            telegram = TelegramInterface(bot, settings.telegram_owner_id, console_approval)
            runtime = await build_runtime(settings, Plugins(owner_approval=telegram))
            async with runtime, telegram.polling(runtime, CLI_SESSION_ID):
                await console_loop(runtime)
        return

    runtime = await build_runtime(settings, Plugins(owner_approval=console_approval))
    async with runtime:
        await console_loop(runtime)


async def console_loop(runtime: AgentRuntime) -> None:
    commands = CommandHandler(runtime)
    io = ConsolePrompter()
    state = ChatState(session_id=CLI_SESSION_ID)

    history = await runtime.sessions.load(state.session_id)
    print(
        f"Модель: {commands.current_model(state) or 'не настроена'}. "
        f"В истории чата {len(history)} сообщений."
    )
    print("Команды: /help. Выход: /exit.\n")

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
            show(event)
        print()


def main() -> None:
    configure_logging(Settings.load())
    try:
        asyncio.run(run_cli())
    except (KeyboardInterrupt, EOFError):
        print()
