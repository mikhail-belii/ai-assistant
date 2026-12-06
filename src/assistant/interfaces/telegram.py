from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramAPIError
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Message,
)

from assistant.config import Settings
from assistant.core.contracts import (
    ApprovalHandler,
    Decision,
    InjectionDetected,
    RiskLevel,
    RunFailed,
    RunFinished,
    RunStarted,
    Task,
    ToolCall,
    ToolCallFinished,
    ToolCallStarted,
)
from assistant.core.runtime import AgentRuntime
from assistant.core.security import describe_codes
from assistant.harness.session_index import SessionIndex
from assistant.interfaces.approval_prompt import format_approval
from assistant.interfaces.commands import ChatState, CommandHandler
from assistant.interfaces.display import OutputCategory
from assistant.interfaces.marketplace_links import marketplace_link_label, marketplace_links
from assistant.observability import set_interface

_TEXT_CHUNK_SIZE = 2000  # Leave room for supplementary Unicode characters.
logger = logging.getLogger(__name__)


async def send_text(
    bot: Bot,
    chat_id: int,
    text: str,
    *,
    private: bool = False,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    for offset in range(0, len(text), _TEXT_CHUNK_SIZE):
        chunk = text[offset : offset + _TEXT_CHUNK_SIZE]
        if reply_markup and offset + _TEXT_CHUNK_SIZE >= len(text):
            await bot.send_message(
                chat_id,
                chunk,
                reply_markup=reply_markup,
                link_preview_options=LinkPreviewOptions(is_disabled=True) if private else None,
            )
        elif private:
            await bot.send_message(
                chat_id, chunk, link_preview_options=LinkPreviewOptions(is_disabled=True)
            )
        else:
            await bot.send_message(chat_id, chunk)


class TelegramPrompter:
    def __init__(self, bot: Bot, chat_id: int) -> None:
        self.bot = bot
        self.chat_id = chat_id

    async def say(self, text: str) -> None:
        await send_text(self.bot, self.chat_id, text)

    async def ask(self, question: str, *, secret: bool = False, default: str | None = None) -> str:
        raise RuntimeError("Интерактивный мастер доступен только в CLI.")


class TelegramInterface:
    def __init__(
        self,
        bot: Bot,
        owner_id: int,
        console_approval: ApprovalHandler,
        *,
        settings: Settings | None = None,
        session_index: SessionIndex | None = None,
    ) -> None:
        self.bot = bot
        self.owner_id = owner_id
        self.console_approval = console_approval
        self.settings = settings
        self._session_index = session_index
        self.dispatcher = Dispatcher()
        self._chats: dict[str, int] = {}
        self._pending: dict[str, tuple[int, asyncio.Future[Decision]]] = {}

    @asynccontextmanager
    async def polling(
        self,
        runtime: AgentRuntime,
        session_id: str,
        *,
        state: ChatState | None = None,
    ) -> AsyncGenerator[None]:
        chat_state = state or ChatState(session_id=session_id)
        self.dispatcher.message.register(
            self._message_handler(runtime, chat_state),
            F.chat.type == "private",
            F.from_user.id == self.owner_id,
            F.text,
        )
        self.dispatcher.callback_query.register(
            self._confirm, F.from_user.id == self.owner_id, F.data.startswith("approval:")
        )
        polling = asyncio.create_task(self._run_polling())
        try:
            yield
        finally:
            if not polling.done():
                try:
                    await self.dispatcher.stop_polling()
                except RuntimeError:
                    polling.cancel()
            with suppress(asyncio.CancelledError):
                await polling

    async def _run_polling(self) -> None:
        try:
            identity = await self.bot.me()
            logger.info("Telegram: https://t.me/%s", identity.username)
            await self.dispatcher.start_polling(  # pyright: ignore[reportUnknownMemberType]
                self.bot,
                handle_signals=False,
                close_bot_session=False,
                allowed_updates=["message", "callback_query"],
            )
        except (TelegramAPIError, OSError) as exc:
            logger.warning("Telegram недоступен (%s). CLI продолжает работу.", type(exc).__name__)

    def _message_handler(
        self, runtime: AgentRuntime, state: ChatState
    ) -> Callable[[Message], Coroutine[None, None, None]]:
        index = self._session_index
        if index is None and self.settings is not None:
            index = SessionIndex(self.settings.resolved_data_dir() / "sessions_index.json")
        workdir = self.settings.resolved_workdir() if self.settings is not None else None
        commands = CommandHandler(
            runtime,
            local_calendar=False,
            settings=self.settings,
            session_index=index,
            workdir=workdir,
        )
        if index is not None and state.model is None:
            entry = index.get(state.session_id)
            if entry is not None and entry.model and entry.model in commands.registry.names():
                state.model = entry.model

        async def handle(message: Message) -> None:
            set_interface("telegram")
            text = (message.text or "").strip()
            if not text:
                return
            chat_id = message.chat.id
            if CommandHandler.is_command(text):
                command, _, argument = text.partition(" ")
                name = command.split("@", 1)[0].lower()
                if name == "/start":
                    await message.answer("Ассистент готов. Отправь поручение или открой /help.")
                elif name == "/help":
                    await message.answer(
                        "Команды Telegram: /start, /help, /models, /model, /check, /new, "
                        "/clear, /chats, /usage, /show, /config, /sandbox, /calendar, /github.\n"
                        "Скиллы: /skill <имя> [задача], "
                        "например /skill web-research <запрос>."
                    )
                elif name in {
                    "/models",
                    "/model",
                    "/check",
                    "/new",
                    "/clear",
                    "/chats",
                    "/usage",
                    "/skill",
                    "/show",
                    "/config",
                    "/sandbox",
                    "/calendar",
                    "/github",
                }:
                    if name == "/clear" and not runtime.is_idle():
                        await message.answer("Дождись завершения задач перед очисткой истории.")
                        return
                    await commands.handle(
                        f"{name} {argument}", state, TelegramPrompter(self.bot, chat_id)
                    )
                    state.session_changed = False
                    if index is not None and self.settings is not None:
                        entry = index.get(state.session_id)
                        current = entry.model if entry is not None else None
                        if state.model != current:
                            index.set_model(
                                state.session_id,
                                str(self.settings.resolved_workdir()),
                                state.model,
                            )
                else:
                    await message.answer("Команда недоступна в Telegram. Список команд: /help.")
                return

            if index is not None and self.settings is not None:
                index.record(state.session_id, str(self.settings.resolved_workdir()), title=text)
            task = Task(
                text=text, session_id=state.session_id, model=state.model, interface="telegram"
            )
            self._chats[task.id] = chat_id
            try:
                handle = await runtime.submit(task)
                with suppress(TelegramAPIError):
                    await self.bot.send_message(chat_id, "Задача принята.")
                async for event in handle.events():
                    if isinstance(event, RunFailed):
                        await message.answer(f"Задача завершилась ошибкой. Трейс: {task.id}")
                    elif isinstance(event, RunFinished):
                        links = marketplace_links(event.new_messages)
                        keyboard = (
                            InlineKeyboardMarkup(
                                inline_keyboard=[
                                    [
                                        InlineKeyboardButton(
                                            text=marketplace_link_label(link), url=link.url
                                        )
                                    ]
                                    for link in links
                                ]
                            )
                            if links
                            else None
                        )
                        await send_text(
                            self.bot,
                            chat_id,
                            event.answer or "Задача завершена.",
                            private=handle.task.private_integration is not None,
                            reply_markup=keyboard,
                        )
                    else:
                        if isinstance(event, RunStarted) and state.outputs.enabled(
                            OutputCategory.RUNTIME
                        ):
                            status = "Выполняю задачу."
                        elif isinstance(event, InjectionDetected) and state.outputs.enabled(
                            OutputCategory.SECURITY
                        ):
                            labels = describe_codes(event.reasons) or "подозрительные указания"
                            where = event.tool or event.origin
                            status = (
                                f"Защита: {where} — попытка внедрения инструкций "
                                f"({labels}). Данные помечены как недоверенные."
                            )
                        elif isinstance(event, ToolCallStarted | ToolCallFinished) and (
                            state.outputs.enabled(OutputCategory.TOOLS)
                        ):
                            if isinstance(event, ToolCallStarted):
                                action = "Вызов инструмента"
                            else:
                                action = "Ошибка инструмента" if event.result.is_error else "Готово"
                            status = f"Шаг {event.step}. {action}: {event.call.name}"
                        else:
                            continue
                        with suppress(TelegramAPIError):
                            await send_text(
                                self.bot,
                                chat_id,
                                status,
                                private=handle.task.private_integration is not None,
                            )
            finally:
                self._chats.pop(task.id, None)

        return handle

    async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
        chat_id = self._chats.get(task.id)
        if chat_id is None:
            return await self.console_approval.request(task, call, risk)

        key = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._pending[key] = chat_id, future
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="Разрешить", callback_data=f"approval:{key}:yes"),
                    InlineKeyboardButton(text="Отклонить", callback_data=f"approval:{key}:no"),
                ]
            ]
        )
        message = None
        try:
            details = format_approval(task, call, risk)
            question = "Разрешить это действие?"
            prompt = f"{details}\n\n{question}"
            if len(prompt) > _TEXT_CHUNK_SIZE:
                await send_text(
                    self.bot,
                    chat_id,
                    f"Запрос {key[:8]}\n\n{details}",
                    private=task.private_integration is not None,
                )
                prompt = f"{question} Запрос {key[:8]}"
            if task.private_integration is not None:
                message = await self.bot.send_message(
                    chat_id,
                    prompt,
                    reply_markup=keyboard,
                    link_preview_options=LinkPreviewOptions(is_disabled=True),
                )
            else:
                message = await self.bot.send_message(chat_id, prompt, reply_markup=keyboard)
            return await asyncio.wait_for(future, timeout=120)
        except TimeoutError:
            return Decision.deny("Владелец не ответил вовремя.")
        except TelegramAPIError:
            return Decision.deny("Не удалось отправить запрос подтверждения в Telegram.")
        finally:
            self._pending.pop(key, None)
            if message is not None:
                with suppress(TelegramAPIError):
                    await message.edit_reply_markup(reply_markup=None)

    async def _confirm(self, query: CallbackQuery) -> None:
        _, _, payload = (query.data or "").partition(":")
        key, _, value = payload.partition(":")
        pending = self._pending.get(key)
        if pending is None or query.message is None or value not in {"yes", "no"}:
            await query.answer("Запрос уже закрыт.")
            return
        chat_id, future = pending
        if query.from_user.id != self.owner_id or query.message.chat.id != chat_id or future.done():
            await query.answer("Запрос недоступен.")
            return
        decision = Decision.approve() if value == "yes" else Decision.deny("Отказ владельца.")
        future.set_result(decision)
        await query.answer("Разрешено." if value == "yes" else "Отклонено.")
