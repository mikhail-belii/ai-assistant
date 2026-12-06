import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from aiogram import Bot
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import GetMe
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message
from pytest import CaptureFixture, MonkeyPatch, mark

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import Decision, RiskLevel, RunFinished, Task
from assistant.core.contracts import Message as ChatMessage
from assistant.core.gateway import GatewayPolicy
from assistant.core.models import (
    ModelProfile,
    ModelRegistry,
    SecretBox,
    SqliteProfileStore,
    generate_secret_key,
)
from assistant.core.tools import StaticToolProvider
from assistant.harness import InMemorySessionStore
from assistant.harness.session_index import SessionIndex
from assistant.interfaces.cli import CLI_SESSION_ID, ConsoleRenderer, console_loop
from assistant.interfaces.commands import ChatState
from assistant.interfaces.telegram import TelegramInterface
from assistant.liquipedia import LiquipediaClient
from assistant.testing import DangerousEchoTool, FakeLLMClient, call, reply_text, reply_tool_calls
from assistant.tools_builtin import marketplace, web
from assistant.tools_builtin.marketplace_pages import article_url, store_search_url
from assistant.tools_builtin.web_pages import WebDocument


async def test_cli_task_completes_while_telegram_connects_and_after_failure(tmp_path: Path) -> None:
    connecting = asyncio.Event()
    fail_connection = asyncio.Event()

    async def unavailable() -> None:
        connecting.set()
        await fail_connection.wait()
        raise TelegramNetworkError(method=GetMe(), message="offline")

    bot = Mock(spec=Bot, me=AsyncMock(side_effect=unavailable))
    telegram = TelegramInterface(bot, owner_id=42, console_approval=Mock())
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(llm=FakeLLMClient([reply_text("first"), reply_text("second")])),
    )
    async with asyncio.timeout(5), runtime, telegram.polling(runtime, CLI_SESSION_ID):
        await connecting.wait()
        first = await runtime.submit(Task(text="hello", session_id=CLI_SESSION_ID))
        result = await first.result()
        assert isinstance(result, RunFinished) and result.answer == "first"
        fail_connection.set()
        await asyncio.sleep(0)
        second = await runtime.submit(Task(text="continue", session_id=CLI_SESSION_ID))
        result = await second.result()
        assert isinstance(result, RunFinished) and result.answer == "second"


async def test_dota2_tournament_in_cli_and_schedule_followup_in_telegram(tmp_path: Path) -> None:
    title = "ESL One/Bangkok/2024"
    source_url = "https://liquipedia.net/dota2/ESL_One/Bangkok/2024"
    source = {
        "page_url": source_url,
        "fetched_at": "2026-12-01T10:00:00Z",
        "is_stale": False,
    }
    data = [
        {"candidates": [{"canonical_title": title, "entity_type": "tournament"}]},
        {"canonical_title": title, "prize_pool": "$1,000,000"},
        {"matches": [{"start_time": "2024-12-15T10:00:00Z", "status": "finished"}]},
    ]
    client = Mock(spec=LiquipediaClient)
    client.call = AsyncMock(
        side_effect=[
            {
                "ok": True,
                "data": item,
                "source": source,
                "warnings": [],
                "coverage": {},
                "error": None,
            }
            for item in data
        ]
    )
    client.close = AsyncMock()
    llm = FakeLLMClient(
        [
            reply_tool_calls(
                call("search_dota2_entities", query="ESL One Bangkok 2024", types=["tournament"])
            ),
            reply_tool_calls(call("get_dota2_tournament", canonical_title=title)),
            reply_text("Призовой фонд ESL One Bangkok — $1 000 000."),
            reply_tool_calls(
                call(
                    "list_dota2_matches",
                    scope_type="tournament",
                    canonical_title=title,
                    status=None,
                )
            ),
            reply_text("Матч начался в 17:00 по Томску."),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(llm=llm, liquipedia=client),
    )
    bot = Mock(spec=Bot, send_message=AsyncMock())
    telegram = TelegramInterface(bot, owner_id=42, console_approval=Mock())
    question = "Расскажи о турнире Dota 2 ESL One Bangkok 2024"
    async with runtime:
        handle = await runtime.submit(Task(text=question, session_id=CLI_SESSION_ID))
        await handle.result()
        handler = telegram._message_handler(  # pyright: ignore[reportPrivateUsage]
            runtime, ChatState(session_id=CLI_SESSION_ID)
        )
        incoming = Mock(spec=Message, chat=Mock(id=42), text="А когда был матч этого турнира?")
        await handler(incoming)

    client.close.assert_awaited_once()
    assert [entry.args[0] for entry in client.call.await_args_list] == [
        "search_dota2_entities",
        "get_dota2_tournament",
        "list_dota2_matches",
    ]
    assert any(question in message.content for message in llm.requests[3].messages)
    assert any(source_url in message.content for message in llm.requests[4].messages)
    bot.send_message.assert_any_await(42, "Матч начался в 17:00 по Томску.")


async def test_marketplace_challenge_keeps_manual_links_in_cli_and_telegram(
    tmp_path: Path, monkeypatch: MonkeyPatch, capsys: CaptureFixture[str]
) -> None:
    marketplace_url = article_url("ozon", "54321")
    title = "Google Pixel 9"
    loaded: list[str] = []

    async def fetch(url: str, *args: object, **kwargs: object) -> WebDocument:
        loaded.append(url)
        return WebDocument(url, "<title>Подтвердите, что вы не робот</title>", "text/html")

    async def discover(
        *args: object, **kwargs: object
    ) -> tuple[list[web.SearchHit], list[web.SearchHit], dict[str, object]]:
        return [], [], {}

    monkeypatch.setattr(marketplace, "fetch_document", fetch)
    monkeypatch.setattr(web.WebSearchTool, "discover", discover)
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("marketplace_search", article="54321", marketplaces=["ozon"])),
            reply_text("Площадка попросила пройти проверку."),
            reply_tool_calls(call("marketplace_search", query=title, marketplaces=["ozon"])),
            reply_text("Карточку можно проверить в магазине."),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False), Plugins(llm=llm)
    )
    send = AsyncMock()
    bot = Mock(spec=Bot, send_message=send)
    telegram = TelegramInterface(bot, owner_id=42, console_approval=Mock())
    question = "Проверь артикул 54321 на Ozon"
    async with runtime:
        first = await runtime.submit(Task(text=question, session_id=CLI_SESSION_ID))
        result = await first.result()
        assert isinstance(result, RunFinished)
        ConsoleRenderer().show(result)
        handler = telegram._message_handler(  # pyright: ignore[reportPrivateUsage]
            runtime, ChatState(session_id=CLI_SESSION_ID)
        )
        incoming = Mock(spec=Message, chat=Mock(id=42), text=f"А теперь найди {title}")
        await handler(incoming)

    assert loaded == [marketplace_url]
    assert marketplace_url in capsys.readouterr().out
    assert any(question in message.content for message in llm.requests[2].messages)
    assert any(
        message.role == "tool" and "challenge_required" in message.content
        for message in llm.requests[3].messages
    )
    sent = send.await_args
    assert sent is not None
    keyboard = sent.kwargs["reply_markup"]
    assert isinstance(keyboard, InlineKeyboardMarkup)
    button = keyboard.inline_keyboard[0][0]
    assert button.text == "Открыть в магазине · Ozon"
    assert button.url == store_search_url("ozon", title)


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
    progress_visible = asyncio.Event()

    async def send(chat_id: int, text: str, **kwargs: object) -> Message:
        if text == f"Шаг 1. Вызов инструмента: {tool.name}":
            progress_visible.set()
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
        await asyncio.wait_for(progress_visible.wait(), timeout=5)
        question = Task(text="Как называется проект?", session_id=CLI_SESSION_ID)
        handle = await runtime.submit(question)
        assert not handle.done
        release_approval.set()
        await telegram_task
        await handle.result()

    assert not tool.calls
    bot.send_message.assert_any_await(42, f"Шаг 1. Ошибка инструмента: {tool.name}")
    assert any(message.content == incoming.text for message in llm.requests[-1].messages)
    bot.send_message.assert_any_await(42, "Действие отклонено")
    callback.answer.assert_awaited_once_with("Отклонено.")
    console.request.assert_not_called()


async def test_telegram_finishes_while_cli_waits_for_permission(tmp_path: Path) -> None:
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def console_decision(*args: object) -> Decision:
        waiting.set()
        await release.wait()
        return Decision.deny("отказ в CLI")

    console = Mock(request=AsyncMock(side_effect=console_decision))
    bot = Mock(spec=Bot, send_message=AsyncMock())
    telegram = TelegramInterface(bot, owner_id=42, console_approval=console)
    tool = DangerousEchoTool()
    llm = FakeLLMClient(
        [
            reply_tool_calls(call(tool.name, text="CLI")),
            reply_text("Ответ Telegram"),
            reply_text("Ответ CLI"),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(llm=llm, owner_approval=telegram, tool_providers=[StaticToolProvider([tool])]),
    )
    handler = telegram._message_handler(  # pyright: ignore[reportPrivateUsage]
        runtime, ChatState(session_id=CLI_SESSION_ID)
    )
    async with runtime:
        cli = await runtime.submit(Task(text="Задача CLI", session_id=CLI_SESSION_ID))
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
            incoming = Mock(spec=Message, chat=Mock(id=42), text="Задача Telegram")
            await asyncio.wait_for(handler(incoming), timeout=5)
            bot.send_message.assert_any_await(42, "Ответ Telegram")
            assert not cli.done and not runtime.is_idle()
        finally:
            release.set()
        result = await cli.result()
        assert isinstance(result, RunFinished) and result.answer == "Ответ CLI"
        history = await runtime.load_history(CLI_SESSION_ID)
    assert [m.content for m in history if m.role == "user"] == ["Задача Telegram", "Задача CLI"]
    assert not tool.calls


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


async def test_chat_switch_is_shared_between_cli_and_telegram(tmp_path: Path) -> None:
    llm = FakeLLMClient([reply_text("ответ")])
    registry = ModelRegistry(
        [ModelProfile(name="local", base_url="http://localhost:4000/v1", model="qwen3:14b")],
        file_default="local",
        store=SqliteProfileStore(tmp_path / "models.db", SecretBox(generate_secret_key())),
        client_factory=lambda profile, key: llm,
        environ={"LITELLM_API_KEY": "sk-gateway"},
        gateway=GatewayPolicy("http://localhost:4000/v1"),
    )
    store = InMemorySessionStore()
    settings = Settings.load(
        None, workdir=tmp_path, data_dir=tmp_path / "data", memory_enabled=False
    )
    runtime = await build_runtime(settings, Plugins(models=registry, session_store=store))
    index = SessionIndex(settings.resolved_data_dir() / "sessions_index.json")
    first = index.new_session(str(settings.resolved_workdir()), title="Первый")
    second = index.new_session(str(settings.resolved_workdir()), title="Второй")
    await store.append(first, [ChatMessage.user("старый контекст")])
    await store.append(second, [ChatMessage.user("новый контекст")])

    bot = Mock(spec=Bot)
    bot.send_message = AsyncMock()
    telegram = TelegramInterface(
        bot, owner_id=42, console_approval=Mock(), settings=settings, session_index=index
    )
    state = ChatState(session_id=first)

    async with runtime:
        handler = telegram._message_handler(runtime, state)  # pyright: ignore[reportPrivateUsage]
        incoming = Mock()
        incoming.chat = Mock(id=42)
        incoming.text = "/chats 1"
        incoming.answer = AsyncMock()
        await handler(incoming)

        assert state.session_id == second

        answers = iter(["вопрос", "/exit"])

        def answer(*_: object) -> str:
            return next(answers)

        with patch("builtins.input", side_effect=answer):
            await console_loop(
                runtime,
                first,
                index,
                settings.resolved_workdir(),
                settings,
                state=state,
            )

    contents = [message.content for message in llm.requests[0].messages]
    assert "новый контекст" in contents
    assert "старый контекст" not in contents
