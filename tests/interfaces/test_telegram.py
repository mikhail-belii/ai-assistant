import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from aiogram import Bot
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import Task
from assistant.core.tools import StaticToolProvider
from assistant.interfaces.cli import CLI_SESSION_ID
from assistant.interfaces.commands import ChatState
from assistant.interfaces.telegram import TelegramInterface
from assistant.testing import DangerousEchoTool, FakeLLMClient, call, reply_text, reply_tool_calls


async def test_telegram_denial_and_history_shared_with_cli(tmp_path: Path) -> None:
    bot = Mock(spec=Bot)
    prompt = Mock(spec=Message)
    prompt.edit_reply_markup = AsyncMock()
    callback = Mock(spec=CallbackQuery)
    callback.from_user = Mock(id=42)
    callback.message = Mock(chat=Mock(id=42))
    callback.answer = AsyncMock()
    console = Mock()
    awaiting_approval = asyncio.Event()
    release_approval = asyncio.Event()

    async def send(chat_id: int, text: str, **kwargs: object) -> Message:
        if keyboard := kwargs.get("reply_markup"):
            awaiting_approval.set()
            await release_approval.wait()
            assert isinstance(keyboard, InlineKeyboardMarkup)
            callback.data = keyboard.inline_keyboard[0][1].callback_data
            await telegram._confirm(callback)  # pyright: ignore[reportPrivateUsage]
        return prompt

    bot.send_message = AsyncMock(side_effect=send)
    telegram = TelegramInterface(bot, owner_id=42, console_approval=console)
    tool = DangerousEchoTool()
    llm = FakeLLMClient(
        [
            reply_tool_calls(call(tool.name, text="Маяк")),
            reply_text("Действие отклонено"),
            reply_text("Маяк"),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(llm=llm, owner_approval=telegram, tool_providers=[StaticToolProvider([tool])]),
    )
    incoming = Mock(spec=Message)
    incoming.chat = Mock(id=42)
    incoming.text = "Проект называется Маяк"

    async with runtime:
        handler = telegram._message_handler(  # pyright: ignore[reportPrivateUsage]
            runtime, ChatState(session_id=CLI_SESSION_ID)
        )
        telegram_task = asyncio.create_task(handler(incoming))
        await asyncio.wait_for(awaiting_approval.wait(), timeout=5)
        bot.send_message.assert_any_await(42, "Задача принята.")
        question = Task(text="Как называется проект?", session_id=CLI_SESSION_ID)
        handle = await runtime.submit(question)
        assert not handle.done
        release_approval.set()
        await telegram_task
        await handle.result()

    assert not tool.calls
    assert any(message.content == incoming.text for message in llm.requests[-1].messages)
    bot.send_message.assert_any_await(42, "Действие отклонено")
    callback.answer.assert_awaited_once_with("Отклонено.")
    console.request.assert_not_called()
