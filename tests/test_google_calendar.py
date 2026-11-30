from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

import httpx
import pytest
from aiogram import Bot
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, LinkPreviewOptions, Message
from pydantic import SecretStr

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import (
    Decision,
    RiskLevel,
    RunFinished,
    Task,
    ToolCall,
    ToolContext,
    ToolError,
)
from assistant.core.contracts import (
    Message as AgentMessage,
)
from assistant.core.models import ModelProfile, ModelRegistry, SecretBox, generate_secret_key
from assistant.google_calendar import SCOPES, CalendarCredentials, GoogleCalendar, TokenResponse
from assistant.harness import InMemorySessionStore, Policy, PolicySet
from assistant.interfaces import google_calendar_auth
from assistant.interfaces.approval_prompt import format_approval
from assistant.interfaces.cli import CLI_SESSION_ID
from assistant.interfaces.commands import ChatState, CommandHandler
from assistant.interfaces.telegram import TelegramInterface
from assistant.testing import FakeLLMClient, call, reply_text, reply_tool_calls
from assistant.tools_builtin.calendar import (
    CancelCalendarEventTool,
    CancelEventArgs,
    CreateCalendarEventTool,
    CreateEventArgs,
    FindCalendarFreeTimeTool,
    FreeTimeArgs,
    GetCalendarSeriesTool,
    GetSeriesArgs,
    ListCalendarEventsTool,
    ListEventsArgs,
)

_ZONE = ZoneInfo("Asia/Tomsk")
_START = "2026-12-09T09:00:00+07:00"
_END = "2026-12-09T15:00:00+07:00"
_EVENT_DETAILS = {
    "event_id": "review",
    "etag": '"v1"',
    "title": "Демо",
    "start": _START,
    "end": "2026-12-09T09:30:00+07:00",
    "effect": "notify",
}


class CalendarTransport:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.event: dict[str, Any] = {
            "id": "review",
            "etag": '"v1"',
            "summary": "Демо",
            "start": {"dateTime": "2026-12-09T02:00:00Z"},
            "end": {"dateTime": "2026-12-09T02:30:00Z"},
            "organizer": {"self": True},
            "attendees": [{}, {"self": True}],
        }
        self.created: dict[str, Any] | None = None
        self.series: dict[str, Any] | None = None
        self.busy_error = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.url.host == "oauth2.googleapis.com":
            assert path == "/token" and b"grant_type=refresh_token" in request.content
            return httpx.Response(200, json={"access_token": "access", "expires_in": 3600})
        assert request.headers["Authorization"] == "Bearer access"
        if path == "/calendar/v3/freeBusy":
            assert json.loads(request.content)["items"] == [{"id": "primary"}]
            result = {
                "busy": [
                    {"start": "2026-12-09T03:00:00Z", "end": "2026-12-09T04:00:00Z"},
                    {"start": "2026-12-09T02:30:00Z", "end": "2026-12-09T03:15:00Z"},
                    {"start": "2026-12-09T05:00:00Z", "end": "2026-12-09T07:40:00Z"},
                ],
                "errors": [{"reason": "notFound"}] if self.busy_error else [],
            }
            return httpx.Response(200, json={"calendars": {"primary": result}})
        if request.method == "GET" and path.endswith("/events"):
            assert request.url.params["singleEvents"] == "true"
            assert request.url.params["orderBy"] == "startTime"
            fields = request.url.params["fields"]
            assert "description" not in fields and "email" not in fields
            all_day = {
                "id": "holiday",
                "etag": '"v2"',
                "summary": "Выходной",
                "start": {"date": "2026-12-09"},
                "end": {"date": "2026-12-10"},
            }
            return httpx.Response(200, json={"items": [all_day, self.event]})
        if request.method == "POST" and path.endswith("/events"):
            event = json.loads(request.content)
            assert "attendees" not in event
            if self.created is not None:
                assert event["id"] == self.created["id"]
                return httpx.Response(409)
            self.created = {**event, "etag": '"created"'}
            return httpx.Response(200, json=self.created)
        if request.method == "GET" and path.endswith("/review"):
            return httpx.Response(200, json=self.event)
        if self.series is not None and path.endswith("/series"):
            if request.method == "GET":
                return httpx.Response(200, json=self.series)
            assert request.method == "DELETE"
            assert request.headers["If-Match"] == self.series["etag"]
            assert request.url.params["sendUpdates"] == "all"
            return httpx.Response(204)
        if request.method == "PATCH" and path.endswith("/review"):
            assert request.headers["If-Match"] == self.event["etag"]
            assert json.loads(request.content) == {"status": "cancelled"}
            assert request.url.params["sendUpdates"] == "all"
            return httpx.Response(200, json={"status": "cancelled"})
        if self.created and request.method == "GET" and path.endswith("/" + self.created["id"]):
            return httpx.Response(200, json=self.created)
        if request.method == "DELETE" and path.endswith("/review"):
            assert request.headers["If-Match"] == self.event["etag"]
            assert request.url.params["sendUpdates"] == "all"
            return httpx.Response(204)
        pytest.fail(f"Unexpected Google request: {request.method} {path}")


@pytest.fixture
def calendar(tmp_path: Path) -> tuple[GoogleCalendar, CalendarTransport]:
    token_file = tmp_path / "credentials.key"
    credentials = CalendarCredentials(
        "desktop", SecretStr("client-secret"), token_file, SecretBox(generate_secret_key())
    )
    credentials.save("refresh-token")
    assert credentials.load() == "refresh-token"
    assert "refresh-token" not in token_file.read_text(encoding="ascii")
    transport = CalendarTransport()
    return GoogleCalendar(credentials, transport=httpx.MockTransport(transport)), transport


def owner_telegram(console: Mock) -> tuple[TelegramInterface, Mock]:
    bot = Mock(spec=Bot)
    telegram = TelegramInterface(bot, owner_id=42, console_approval=console)

    async def send(chat_id: int, text: str, **kwargs: object) -> Message:
        message = Mock(spec=Message, chat=Mock(id=chat_id), edit_reply_markup=AsyncMock())
        if isinstance(keyboard := kwargs.get("reply_markup"), InlineKeyboardMarkup):
            callback = Mock(
                spec=CallbackQuery,
                from_user=Mock(id=42),
                message=message,
                data=keyboard.inline_keyboard[0][0].callback_data,
                answer=AsyncMock(),
            )
            await telegram._confirm(callback)  # pyright: ignore[reportPrivateUsage]
        return message

    bot.send_message = AsyncMock(side_effect=send)
    return telegram, bot


async def test_calendar_reads_in_telegram_and_changes_in_same_console_session(
    tmp_path: Path, calendar: tuple[GoogleCalendar, CalendarTransport]
) -> None:
    google, transport = calendar
    console = Mock()
    console.request = AsyncMock(
        side_effect=[
            Decision.approve(),
            Decision.deny(),
            Decision.approve(),
            Decision.approve(),
            Decision.approve(),
            Decision.approve(),
        ]
    )
    telegram, bot = owner_telegram(console)
    llm = FakeLLMClient(
        [
            reply_tool_calls(
                call("calendar_list_events", start=_START, end=_END),
                call("calendar_find_free_time", start=_START, end=_END, min_minutes=30),
            ),
            reply_text("В календаре Демо и Выходной."),
            reply_tool_calls(call("calendar_cancel_event", **_EVENT_DETAILS)),
            reply_text("Отмена отклонена."),
            reply_tool_calls(call("calendar_cancel_event", **_EVENT_DETAILS)),
            reply_text("Демо отменено."),
            reply_tool_calls(
                call("calendar_create_event", title="Встреча", start=_START, end=_END)
            ),
            reply_text("Встреча запланирована."),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(
            llm=llm,
            session_store=InMemorySessionStore(),
            owner_approval=telegram,
            google_calendar=google,
            policies=PolicySet(owner=Policy(approval_required_from=None)),
        ),
    )
    async with runtime:
        handler = telegram._message_handler(  # pyright: ignore[reportPrivateUsage]
            runtime, ChatState(session_id=CLI_SESSION_ID)
        )
        incoming = Mock(spec=Message)
        incoming.chat = Mock(id=42)
        incoming.text = "Что в календаре?"
        await handler(incoming)
        for message in ("Отмени Демо", "Теперь отмени Демо", "Запланируй Встречу"):
            task = Task(text=message, interface="cli", session_id=CLI_SESSION_ID)
            await (await runtime.submit(task)).result()

    bot.send_message.assert_any_await(
        42,
        "В календаре Демо и Выходной.",
        link_preview_options=LinkPreviewOptions(is_disabled=True),
    )
    assert any(m.content == incoming.text for m in llm.requests[2].messages)
    results = [json.loads(m.content) for m in llm.requests[1].messages if m.role == "tool"]
    assert results[0]["events"][0]["start"] == "2026-12-09"
    assert results[0]["events"][1] == _EVENT_DETAILS
    assert results[1]["free"] == [
        {"start": _START, "end": "2026-12-09T09:30:00+07:00"},
        {"start": "2026-12-09T11:00:00+07:00", "end": "2026-12-09T12:00:00+07:00"},
    ]
    assert sum(request.url.host == "oauth2.googleapis.com" for request in transport.requests) == 1
    assert sum(request.method == "DELETE" for request in transport.requests) == 1
    assert transport.created is not None and transport.created["summary"] == "Встреча"
    assert console.request.await_count == 6
    task, tool_call, risk = console.request.await_args_list[1].args
    prompt = format_approval(task, tool_call, risk)
    assert "Демо" in prompt and "Google уведомит приглашённых" in prompt and "09:00" in prompt
    assert "review" not in prompt and "etag" not in prompt


async def test_calendar_access_denial_precedes_model_and_google_calls(
    tmp_path: Path, calendar: tuple[GoogleCalendar, CalendarTransport]
) -> None:
    google, transport = calendar
    approve = Mock(request=AsyncMock(return_value=Decision.deny()))
    llm = FakeLLMClient([])
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(llm=llm, google_calendar=google, owner_approval=approve),
    )
    async with runtime:
        handle = await runtime.submit(Task(text="/calendar ask Что у меня завтра?"))
        result = await handle.result()
    assert isinstance(result, RunFinished) and "отклонён" in result.answer
    assert not llm.requests and not transport.requests
    assert await runtime.sessions.load(handle.task.session_id) == []
    _, access, _ = approve.request.await_args.args
    assert access.name == "calendar_access"


async def test_calendar_history_and_tools_are_isolated_from_general_tasks(
    tmp_path: Path,
    calendar: tuple[GoogleCalendar, CalendarTransport],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    google, transport = calendar
    blocked_search = AsyncMock()
    monkeypatch.setattr("assistant.tools_builtin.web.WebSearchTool.run", blocked_search)
    sessions = InMemorySessionStore()
    await sessions.append(
        CLI_SESSION_ID,
        [
            AgentMessage.user("Старый приватный запрос"),
            AgentMessage.assistant(tool_calls=[call("calendar_list_events", call_id="old")]),
            AgentMessage.tool("old", "Старые приватные данные"),
            AgentMessage.assistant("Старый приватный ответ"),
            AgentMessage.user("Обычный контекст"),
            AgentMessage.assistant("Обычный ответ"),
        ],
    )
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("calendar_list_events", start=_START, end=_END)),
            reply_tool_calls(call("web_search", query="Пример проверки политики")),
            reply_text("Приватное расписание"),
            reply_tool_calls(call("calendar_list_events", start=_START, end=_END)),
            reply_text("Обычный ответ"),
        ]
    )
    approve = Mock(request=AsyncMock(return_value=Decision.approve()))
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False, trace_capture_content=True),
        Plugins(llm=llm, google_calendar=google, owner_approval=approve, session_store=sessions),
    )
    async with runtime:
        private = await runtime.submit(
            Task(text="/calendar ask Расписание", session_id=CLI_SESSION_ID)
        )
        await private.result()
        general = await runtime.submit(Task(text="Обычный запрос", session_id=CLI_SESSION_ID))
        await general.result()

    assert {tool.name for tool in llm.requests[0].tools} == {
        "calendar_list_events",
        "calendar_find_free_time",
        "calendar_create_event",
        "calendar_cancel_event",
        "calendar_get_series",
    }
    assert not any("Обычный контекст" in msg.content for msg in llm.requests[0].messages)
    assert blocked_search.await_count == 0
    assert sum(request.url.path.endswith("/events") for request in transport.requests) == 1
    assert all(not tool.name.startswith("calendar_") for tool in llm.requests[3].tools)
    assert not any("приватн" in msg.content.lower() for msg in llm.requests[3].messages)
    assert not any(
        msg.content == "Приватное расписание" for msg in await sessions.load(CLI_SESSION_ID)
    )
    assert not (tmp_path / ".assistant" / "traces" / f"{private.task.id}.jsonl").exists()
    assert approve.request.await_count == 1


async def test_invalid_calendar_write_stops_before_operation_approval(
    tmp_path: Path, calendar: tuple[GoogleCalendar, CalendarTransport]
) -> None:
    google, transport = calendar
    approve = Mock(request=AsyncMock(return_value=Decision.approve()))
    llm = FakeLLMClient(
        [
            reply_tool_calls(
                call("calendar_create_event", title="План", start=1800000000, end=_END)
            ),
            reply_text("Уточните время."),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(llm=llm, google_calendar=google, owner_approval=approve),
    )
    async with runtime:
        await (await runtime.submit(Task(text="Создай событие"))).result()
    assert approve.request.await_count == 1
    assert not transport.requests
    assert any("ISO 8601" in message.content for message in llm.requests[1].messages)


async def test_switching_calendar_models_does_not_forward_previous_turn(
    tmp_path: Path, calendar: tuple[GoogleCalendar, CalendarTransport]
) -> None:
    google, _ = calendar
    clients = {
        "first": FakeLLMClient([reply_text("Первое личное расписание")]),
        "second": FakeLLMClient([reply_text("Второй ответ")]),
    }
    models = ModelRegistry(
        [
            ModelProfile(name=name, base_url=f"https://{name}.test/v1", model=name)
            for name in clients
        ],
        file_default="first",
        client_factory=lambda profile, key: clients[profile.name],
    )
    approve = Mock(request=AsyncMock(return_value=Decision.approve()))
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(models=models, google_calendar=google, owner_approval=approve),
    )
    async with runtime:
        await (await runtime.submit(Task(text="Что у меня завтра?"))).result()
        await (
            await runtime.submit(Task(text="/calendar ask А на неделе?", model="second"))
        ).result()

    first_access = approve.request.await_args_list[0].args[1]
    second_access = approve.request.await_args_list[1].args[1]
    assert first_access.arguments["host"] == "first.test"
    assert second_access.arguments["host"] == "second.test"
    assert not any(
        "Первое личное расписание" in message.content
        for message in clients["second"].requests[0].messages
    )


async def test_calendar_rejects_stale_events_and_does_not_infer_free_time_on_error(
    tmp_path: Path, calendar: tuple[GoogleCalendar, CalendarTransport]
) -> None:
    google, transport = calendar
    ctx = ToolContext(task=Task(text="Отмени Демо"), workdir=tmp_path)
    run = CancelCalendarEventTool(google, _ZONE)
    params = CancelEventArgs.model_validate(_EVENT_DETAILS)
    transport.event["etag"] = '"modified"'
    with pytest.raises(ToolError, match="Событие изменилось"):
        await run.run(params, ctx)
    transport.event["recurrence"] = ["RRULE:FREQ=DAILY"]
    with pytest.raises(ToolError, match="конкретную дату"):
        await run.run(params, ctx)
    assert all(request.method != "DELETE" for request in transport.requests)

    args = FreeTimeArgs.model_validate({"start": _START, "end": _END})
    find = FindCalendarFreeTimeTool(google, _ZONE)
    transport.busy_error = True
    with pytest.raises(ToolError, match="Не удалось проверить занятость"):
        await find.run(args, ctx)
    request_count = len(transport.requests)
    with pytest.raises(ToolError, match="только у владельца"):
        await find.run(
            args, ToolContext(task=Task(text="Календарь", source="autonomous"), workdir=tmp_path)
        )
    assert len(transport.requests) == request_count


async def test_create_calendar_event_retries_without_creating_duplicates(
    tmp_path: Path, calendar: tuple[GoogleCalendar, CalendarTransport]
) -> None:
    google, _ = calendar
    args = CreateEventArgs.model_validate({"title": "План", "start": _START, "end": _END})
    ctx = ToolContext(task=Task(text="Поставь событие"), workdir=tmp_path)
    tool = CreateCalendarEventTool(google, _ZONE)
    created = await tool.run(args, ctx)
    assert created == await tool.run(args, ctx)
    assert created.content.startswith("Событие запланировано\n«План»\n09.12.2026 в 09:00")

    approval = format_approval(
        ctx.task,
        ToolCall(id="create-1", name=tool.name, arguments=args.model_dump(mode="json")),
        RiskLevel.DANGEROUS,
    )
    assert "Создать событие" in approval and "План" in approval


@pytest.mark.parametrize(
    ("limit", "rule_tail", "label"),
    [
        ({"count": 4}, "COUNT=4", "всего 4"),
        ({"until": "2027-03-14"}, "UNTIL=20270315T035959Z", "до 14.03.2027 включительно"),
    ],
)
async def test_create_calendar_series_uses_local_time_and_reports_recurrence(
    tmp_path: Path,
    calendar: tuple[GoogleCalendar, CalendarTransport],
    limit: dict[str, int | str],
    rule_tail: str,
    label: str,
) -> None:
    google, transport = calendar
    zone = ZoneInfo("America/New_York")
    params = {
        "title": "План",
        "start": "2027-03-07T09:00:00-05:00",
        "end": "2027-03-07T09:30:00-05:00",
        "recurrence": {"frequency": "weekly", "weekdays": ["SU", "WE"], **limit},
    }
    args = CreateEventArgs.model_validate(params)
    ctx = ToolContext(task=Task(text="Запланируй повтор"), workdir=tmp_path)
    create = CreateCalendarEventTool(google, zone)
    result = await create.run(args, ctx)
    assert "Серия запланирована" in result.content
    assert f"Повтор — еженедельно (ср, вс), {label}" in result.content
    assert transport.created is not None
    assert transport.created["start"] == {
        "dateTime": params["start"],
        "timeZone": "America/New_York",
    }
    assert transport.created["recurrence"] == [f"RRULE:FREQ=WEEKLY;BYDAY=WE,SU;{rule_tail}"]
    assert await create.run(args, ctx) == result
    approval = format_approval(
        ctx.task,
        ToolCall(id="create-series", name=create.name, arguments=params),
        RiskLevel.DANGEROUS,
    )
    assert "Создать серию событий" in approval and label in approval
    assert "RRULE" not in approval


async def test_calendar_cancel_distinguishes_one_occurrence_from_entire_series(
    tmp_path: Path, calendar: tuple[GoogleCalendar, CalendarTransport]
) -> None:
    google, transport = calendar
    transport.series = {
        **transport.event,
        "id": "series",
        "etag": '"series-v1"',
        "recurrence": ["RRULE:FREQ=WEEKLY"],
    }
    transport.event["recurringEventId"] = "series"
    ctx = ToolContext(task=Task(text="Отмени Демо"), workdir=tmp_path)
    listing = await ListCalendarEventsTool(google, _ZONE).run(
        ListEventsArgs.model_validate({"start": _START, "end": _END}), ctx
    )
    occurrence = json.loads(listing.content)["events"][1]
    assert occurrence["series_id"] == "series"
    series = await GetCalendarSeriesTool(google, _ZONE).run(
        GetSeriesArgs(series_id=occurrence["series_id"]), ctx
    )
    series_details = json.loads(series.content)
    assert series_details["scope"] == "series"
    cancel = CancelCalendarEventTool(google, _ZONE)
    with pytest.raises(ToolError, match="Выберите конкретную дату"):
        await cancel.run(CancelEventArgs.model_validate({**series_details, "scope": "event"}), ctx)
    with pytest.raises(ToolError, match="получите её данные"):
        await cancel.run(CancelEventArgs.model_validate({**occurrence, "scope": "series"}), ctx)
    assert all(request.method not in {"PATCH", "DELETE"} for request in transport.requests)
    occurrence_result = await cancel.run(CancelEventArgs.model_validate(occurrence), ctx)
    series_result = await cancel.run(CancelEventArgs.model_validate(series_details), ctx)
    assert occurrence_result.content.startswith("Событие отменено")
    assert series_result.content.startswith("Серия отменена")
    mutations = [
        (request.method, request.url.path.rsplit("/", 1)[-1])
        for request in transport.requests
        if request.method in {"PATCH", "DELETE"}
    ]
    assert mutations == [("PATCH", "review"), ("DELETE", "series")]
    approval = format_approval(ctx.task, call(cancel.name, **series_details), RiskLevel.DANGEROUS)
    assert "Отменить всю серию" in approval and "Объём отмены — вся серия" in approval
    assert "series-v1" not in approval


async def test_desktop_oauth_checks_state_and_saves_encrypted_refresh_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials = CalendarCredentials(
        "desktop",
        SecretStr("client-secret"),
        tmp_path / "credentials.key",
        SecretBox(generate_secret_key()),
    )
    loop = asyncio.get_running_loop()
    urls = asyncio.Queue[str]()

    def open_browser(url: str) -> bool:
        loop.call_soon_threadsafe(urls.put_nowait, url)
        return True

    exchange = AsyncMock(
        return_value=TokenResponse(
            access_token=SecretStr("access"),
            expires_in=3600,
            refresh_token=SecretStr("new-refresh"),
            scope=" ".join(SCOPES),
        )
    )
    monkeypatch.setattr("builtins.input", Mock(return_value="да"))
    monkeypatch.setattr(google_calendar_auth.webbrowser, "open", open_browser)
    monkeypatch.setattr(google_calendar_auth, "request_token", exchange)
    connect = asyncio.create_task(
        google_calendar_auth._connect(credentials)  # pyright: ignore[reportPrivateUsage]
    )
    params = parse_qs(urlsplit(await asyncio.wait_for(urls.get(), timeout=5)).query)
    redirect_uri = params["redirect_uri"][0]
    async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
        wrong_state = await client.get(redirect_uri, params={"code": "wrong", "state": "wrong"})
        callback = await client.get(
            redirect_uri, params={"code": "authorized", "state": params["state"][0]}
        )
    await asyncio.wait_for(connect, timeout=5)

    assert wrong_state.status_code == 400 and callback.status_code == 200
    assert params["scope"] == [" ".join(SCOPES)] and params["access_type"] == ["offline"]
    exchange.assert_awaited_once()
    assert exchange.await_args is not None
    form = exchange.await_args.kwargs
    assert form["code"] == "authorized" and form["redirect_uri"] == redirect_uri
    digest = hashlib.sha256(form["code_verifier"].encode()).digest()
    assert params["code_challenge"] == [base64.urlsafe_b64encode(digest).decode().rstrip("=")]
    assert credentials.load() == "new-refresh"
    assert "new-refresh" not in credentials.token_file.read_text(encoding="ascii")


async def test_calendar_wizard_imports_client_and_enables_telegram_without_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# existing settings\nASSISTANT_MEMORY_ENABLED=false\n", encoding="utf-8")
    client_file = tmp_path / "credentials.desktop.json"
    client_file.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "demo.apps.googleusercontent.com",
                    "client_secret": "demo-secret",
                }
            }
        ),
        encoding="utf-8",
    )
    settings = Settings.load(env_file, workdir=tmp_path)
    authorize = AsyncMock(return_value="refresh-token")
    monkeypatch.setattr("assistant.interfaces.commands.authorize_calendar", authorize)
    transport = CalendarTransport()

    def mock_calendar(credentials: CalendarCredentials) -> GoogleCalendar:
        return GoogleCalendar(credentials, transport=httpx.MockTransport(transport))

    monkeypatch.setattr("assistant.interfaces.commands.GoogleCalendar", mock_calendar)

    async def revoke(credentials: CalendarCredentials) -> None:
        assert credentials.load() == "refresh-token"
        credentials.token_file.unlink()

    monkeypatch.setattr("assistant.interfaces.commands.revoke_calendar", revoke)
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("calendar_list_events", start=_START, end=_END)),
            reply_text("В календаре Демо."),
        ]
    )
    telegram, bot = owner_telegram(Mock())
    runtime = await build_runtime(
        settings, Plugins(llm=llm, session_store=InMemorySessionStore(), owner_approval=telegram)
    )
    local = CommandHandler(runtime)
    console_io = Mock()
    console_io.say = AsyncMock()
    console_io.ask = AsyncMock(side_effect=[f'"{client_file}"', "да", "да"])
    state = ChatState(session_id=CLI_SESSION_ID)
    async with runtime:
        handler = telegram._message_handler(runtime, state)  # pyright: ignore[reportPrivateUsage]
        incoming = Mock(spec=Message)
        incoming.chat = Mock(id=42)
        incoming.text = "/calendar connect"
        await handler(incoming)
        authorize.assert_not_called()
        assert runtime.agent.tools.get("calendar_list_events") is None
        bot.send_message.assert_any_await(
            42, "Выполните /calendar connect в консоли на компьютере с ассистентом."
        )

        await local.handle("/calendar", state, console_io)
        authorize.assert_awaited_once()
        assert runtime.agent.tools.get("calendar_list_events") is not None
        assert env_file.read_text(encoding="utf-8").startswith("# existing settings\n")
        configured = Settings.load(env_file, workdir=tmp_path)
        credentials = CalendarCredentials.from_settings(configured)
        assert credentials.client_id == "demo.apps.googleusercontent.com"
        assert credentials.load() == "refresh-token"

        incoming.text = "Что у меня завтра?"
        await handler(incoming)
        bot.send_message.assert_any_await(
            42, "В календаре Демо.", link_preview_options=LinkPreviewOptions(is_disabled=True)
        )
        assert any("## Google Calendar" in message.content for message in llm.requests[0].messages)

        await local.handle("/calendar disconnect", state, console_io)
        assert runtime.agent.tools.get("calendar_list_events") is None
        assert not credentials.token_file.exists()
        console_io.say.assert_any_await("Доступ к Google Calendar отозван.")


async def test_calendar_wizard_reuses_configured_oauth_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings.load(
        None,
        workdir=tmp_path,
        memory_enabled=False,
        google_calendar_client_id="existing.apps.googleusercontent.com",
        google_calendar_client_secret=SecretStr("existing-secret"),
        secret_key=SecretStr(generate_secret_key()),
    )
    authorize = AsyncMock(return_value="refresh-token")
    monkeypatch.setattr("assistant.interfaces.commands.authorize_calendar", authorize)
    runtime = await build_runtime(settings, Plugins(llm=FakeLLMClient([])))
    io = Mock()
    io.say = AsyncMock()
    io.ask = AsyncMock(side_effect=["нет", "да"])
    commands = CommandHandler(runtime)
    state = ChatState(session_id=CLI_SESSION_ID)

    await commands.handle("/calendar", state, io)
    authorize.assert_not_awaited()
    await commands.handle("/calendar connect", state, io)

    authorize.assert_awaited_once()
    assert io.ask.await_count == 2
    assert CalendarCredentials.from_settings(settings).load() == "refresh-token"
    assert not (tmp_path / ".env").exists()
