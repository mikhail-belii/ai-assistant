import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from aiogram import Bot
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message
from pytest import mark

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import RiskLevel, Task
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


@mark.parametrize("long_command", [False, True])
async def test_telegram_approval_shows_reason_command_and_owner_buttons(long_command: bool) -> None:
    bot = Mock(spec=Bot)
    console = Mock()
    telegram = TelegramInterface(bot, owner_id=42, console_approval=console)
    task = Task(text="Извлеки текст из страницы")
    telegram._chats[task.id] = 42  # pyright: ignore[reportPrivateUsage]
    command = """python -c "print('ok\\n')" """
    if long_command:
        command += "x" * 2100
    command += "\x1b[2J"
    sent: list[str] = []
    message = Mock(spec=Message)
    message.edit_reply_markup = AsyncMock()

    async def send(chat_id: int, text: str, **kwargs: object) -> Message:
        assert chat_id == 42
        sent.append(text)
        keyboard = kwargs.get("reply_markup")
        if isinstance(keyboard, InlineKeyboardMarkup):
            buttons = keyboard.inline_keyboard[0]
            assert [button.text for button in buttons] == ["Разрешить", "Отклонить"]
            callback = Mock(spec=CallbackQuery)
            callback.data = buttons[0].callback_data
            callback.message = Mock(chat=Mock(id=42))
            callback.answer = AsyncMock()
            callback.from_user = Mock(id=99)
            await telegram._confirm(callback)  # pyright: ignore[reportPrivateUsage]
            callback.answer.assert_awaited_once_with("Запрос недоступен.")
            callback.from_user = Mock(id=42)
            await telegram._confirm(callback)  # pyright: ignore[reportPrivateUsage]
            callback.answer.assert_awaited_with("Разрешено.")
        return message

    bot.send_message = AsyncMock(side_effect=send)
    decision = await telegram.request(
        task,
        call(
            "run_command",
            command=command,
            timeout_s=60,
            reason="Прочитать kp.html и сохранить чистый текст в kp.txt",
        ),
        RiskLevel.DANGEROUS,
    )
    assert decision.approved
    assert len(sent) == (3 if long_command else 1)
    details = "".join(sent)
    assert "Прочитать kp.html и сохранить чистый текст в kp.txt" in details
    assert "Риск — высокий" in details and "Лимит времени — 60 с" in details
    assert command.replace("\x1b", r"\x1b") in details
    assert "\x1b" not in details and '"command":' not in details
    assert "Разрешить это действие?" in sent[-1]
    message.edit_reply_markup.assert_awaited_once_with(reply_markup=None)
