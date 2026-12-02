from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, Field, StringConstraints, field_validator

from assistant.config import Settings
from assistant.core.contracts import RiskLevel, Tool, ToolContext, ToolError, ToolResult
from assistant.core.tools import ToolRegistry
from assistant.google_calendar import (
    BusyPeriod,
    CalendarError,
    CalendarEvent,
    CalendarRecurrence,
    Cancellation,
    GoogleCalendar,
)

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


def _require_owner(ctx: ToolContext) -> None:
    if ctx.task.source != "owner":
        raise ToolError("Доступ к личному календарю есть только у владельца.")


class TimeRange(BaseModel):
    start: AwareDatetime = Field(description="Начало, ISO 8601 с часовым смещением.")
    end: AwareDatetime = Field(description="Конец, ISO 8601 с часовым смещением.")

    @field_validator("start", "end", mode="before")
    @classmethod
    def _parse_time(cls, value: object) -> datetime:
        if isinstance(value, datetime):
            return value
        if not isinstance(value, str):
            raise ValueError("Укажите дату и время строкой ISO 8601 с часовым смещением.")
        return datetime.fromisoformat(value)

    def interval(self, *, limit: bool = False) -> tuple[datetime, datetime]:
        start, end = self.start.astimezone(UTC), self.end.astimezone(UTC)
        if end <= start:
            raise ToolError("Время окончания должно быть позже начала.")
        if limit and end - start > timedelta(days=31, hours=1):
            raise ToolError("Разбейте запрос к календарю на периоды до 31 дня.")
        return start, end


class ListEventsArgs(TimeRange):
    page_token: str | None = Field(
        default=None, max_length=2048, description="next_page_token из предыдущего ответа."
    )


class ListCalendarEventsTool(Tool[ListEventsArgs]):
    name = "calendar_list_events"
    description = (
        "Показать события основного Google Calendar за указанный период. "
        "Для отмены возьми поля нужного события из этого результата. "
        "В ответе владельцу показывай название и время."
    )
    args_model = ListEventsArgs

    def __init__(self, calendar: GoogleCalendar, zone: ZoneInfo) -> None:
        self._calendar = calendar
        self._zone = zone

    async def run(self, args: ListEventsArgs, ctx: ToolContext) -> ToolResult:
        _require_owner(ctx)
        start, end = args.interval(limit=True)
        page = await self._calendar.events(start, end, args.page_token)
        events: list[dict[str, str]] = []
        for event in page.items:
            if event.status != "cancelled":
                details = _event_details(event, self._zone)
                if event.recurring_event_id is not None:
                    details["series_id"] = event.recurring_event_id
                events.append(details)
        return ToolResult.ok(
            json.dumps(
                {"events": events, "next_page_token": page.next_page_token}, ensure_ascii=False
            )
        )


class FreeTimeArgs(TimeRange):
    min_minutes: int = Field(
        default=30, ge=1, le=44640, description="Минимальная длительность окна."
    )


class FindCalendarFreeTimeTool(Tool[FreeTimeArgs]):
    name = "calendar_find_free_time"
    description = (
        "Найти свободные интервалы нужной длительности в основном Google Calendar. "
        "Подбирай границы по просьбе владельца, включая рабочие часы, если он их указал."
    )
    args_model = FreeTimeArgs

    def __init__(self, calendar: GoogleCalendar, zone: ZoneInfo) -> None:
        self._calendar = calendar
        self._zone = zone

    async def run(self, args: FreeTimeArgs, ctx: ToolContext) -> ToolResult:
        _require_owner(ctx)
        start, end = args.interval(limit=True)
        busy = await self._calendar.busy(start, end)
        windows = _free_windows(start, end, busy, timedelta(minutes=args.min_minutes))
        result = [
            {"start": _local_iso(left, self._zone), "end": _local_iso(right, self._zone)}
            for left, right in windows[:20]
        ]
        return ToolResult.ok(
            json.dumps({"free": result, "has_more": len(windows) > len(result)}, ensure_ascii=False)
        )


def _free_windows(
    start: datetime, end: datetime, busy: list[BusyPeriod], minimum: timedelta
) -> list[tuple[datetime, datetime]]:
    windows: list[tuple[datetime, datetime]] = []
    cursor = start
    for period in sorted(busy, key=lambda item: item.start):
        left, right = max(start, period.start), min(end, period.end)
        if right <= left:
            continue
        if left - cursor >= minimum:
            windows.append((cursor, left))
        cursor = max(cursor, right)
    if end - cursor >= minimum:
        windows.append((cursor, end))
    return windows


class CreateEventArgs(TimeRange):
    title: Title = Field(description="Название нового события.")
    recurrence: CalendarRecurrence | None = Field(
        default=None, description="Периодичность. Передавай только для повторяющегося события."
    )


class CreateCalendarEventTool(Tool[CreateEventArgs]):
    name = "calendar_create_event"
    description = (
        "Запланировать разовое или повторяющееся событие в основном Google Calendar. "
        "Уточни название, начало и время окончания или длительность, если они неясны. "
        "Для серии укажи параметры recurrence и время первого события. "
        "Инструмент запрашивает подтверждение. Событие создаётся без приглашений."
    )
    args_model = CreateEventArgs
    risk = RiskLevel.DANGEROUS

    def __init__(self, calendar: GoogleCalendar, zone: ZoneInfo) -> None:
        self._calendar = calendar
        self._zone = zone

    async def run(self, args: CreateEventArgs, ctx: ToolContext) -> ToolResult:
        _require_owner(ctx)
        start, end = args.interval()
        event = await self._calendar.create(
            ctx.task.id, args.title, start, end, zone=self._zone, recurrence=args.recurrence
        )
        summary = _event_summary(event, self._zone)
        if args.recurrence is None:
            return ToolResult.ok(f"Событие запланировано\n{summary}")
        return ToolResult.ok(f"Серия запланирована\n{summary}\n{args.recurrence.describe()}")


class GetSeriesArgs(BaseModel):
    series_id: str = Field(min_length=1, max_length=1024, description="series_id из расписания.")


class GetCalendarSeriesTool(Tool[GetSeriesArgs]):
    name = "calendar_get_series"
    description = (
        "Уточнить данные всей серии перед отменой. Используй series_id из calendar_list_events. "
        "Вызывай, только когда владелец явно попросил отменить всю серию."
    )
    args_model = GetSeriesArgs

    def __init__(self, calendar: GoogleCalendar, zone: ZoneInfo) -> None:
        self._calendar = calendar
        self._zone = zone

    async def run(self, args: GetSeriesArgs, ctx: ToolContext) -> ToolResult:
        _require_owner(ctx)
        event = await self._calendar.event(args.series_id)
        if not event.recurrence or event.status == "cancelled":
            raise ToolError("Действующая серия событий не найдена.")
        details = _event_details(event, self._zone)
        details["scope"] = "series"
        return ToolResult.ok(json.dumps(details, ensure_ascii=False))


class CancelEventArgs(BaseModel):
    event_id: str = Field(min_length=1, max_length=1024)
    etag: str = Field(min_length=1, max_length=256)
    title: Title
    start: str = Field(min_length=10, max_length=40)
    end: str = Field(min_length=10, max_length=40)
    effect: Cancellation = Field(
        description="Действие из поля effect выбранного события, передай его без изменений."
    )
    scope: Literal["event", "series"] = Field(
        default="event", description="event — одна дата, series — вся серия по явной просьбе."
    )


class CancelCalendarEventTool(Tool[CancelEventArgs]):
    name = "calendar_cancel_event"
    description = (
        "Отменить событие Google Calendar или снять участие владельца в приглашённом событии. "
        "Для одной даты возьми event_id, etag, title, start, end и effect из calendar_list_events. "
        "Для всей серии передай данные из calendar_get_series со scope=series. "
        "Если масштаб отмены неясен, уточни его у владельца."
    )
    args_model = CancelEventArgs
    risk = RiskLevel.DANGEROUS

    def __init__(self, calendar: GoogleCalendar, zone: ZoneInfo) -> None:
        self._calendar = calendar
        self._zone = zone

    async def run(self, args: CancelEventArgs, ctx: ToolContext) -> ToolResult:
        _require_owner(ctx)
        event = await self._calendar.event(args.event_id)
        if event.recurrence and args.scope == "event":
            raise ToolError("Выберите конкретную дату повторяющегося события.")
        if args.scope == "series" and (
            not event.recurrence or event.recurring_event_id is not None
        ):
            raise ToolError("Для отмены всей серии получите её данные через calendar_get_series.")
        if event.status == "cancelled" or _event_details(event, self._zone) != args.model_dump(
            exclude={"scope"}
        ):
            raise ToolError("Событие изменилось. Обновите расписание и подтвердите отмену заново.")
        await self._calendar.cancel(event)
        if args.scope == "series":
            action = (
                "Серия убрана из вашего календаря" if args.effect == "remove" else "Серия отменена"
            )
        else:
            action = (
                "Событие убрано из вашего календаря"
                if args.effect == "remove"
                else "Событие отменено"
            )
        return ToolResult.ok(f"{action}\n{_event_summary(event, self._zone)}")


def _event_details(event: CalendarEvent, zone: ZoneInfo) -> dict[str, str]:
    return {
        "event_id": event.id,
        "etag": event.etag,
        "title": event.title,
        "start": _local_iso(event.start.value(), zone),
        "end": _local_iso(event.end.value(), zone),
        "effect": event.cancellation,
    }


def _local_iso(value: date | datetime, zone: ZoneInfo) -> str:
    return value.astimezone(zone).isoformat() if isinstance(value, datetime) else value.isoformat()


def _event_summary(event: CalendarEvent, zone: ZoneInfo) -> str:
    start, end = event.start.value(), event.end.value()
    if isinstance(start, datetime) and isinstance(end, datetime):
        left, right = start.astimezone(zone), end.astimezone(zone)
        time = "%H:%M:%S" if left.second or right.second else "%H:%M"
        when = f"{left:%d.%m.%Y} в {left:{time}} — {right:%d.%m.%Y} в {right:{time}}"
    else:
        last_day = end - timedelta(days=1)
        when = (
            f"{start:%d.%m.%Y}, весь день"
            if start == last_day
            else f"{start:%d.%m.%Y} — {last_day:%d.%m.%Y}, весь день"
        )
    return f"«{event.title}»\n{when}"


class CalendarConnection:
    _tool_types = (
        ListCalendarEventsTool,
        FindCalendarFreeTimeTool,
        CreateCalendarEventTool,
        GetCalendarSeriesTool,
        CancelCalendarEventTool,
    )

    def __init__(self, settings: Settings, registry: ToolRegistry) -> None:
        self.settings = settings
        self.client: GoogleCalendar | None = None
        self._registry = registry

    def check_tool_names(self) -> None:
        if self.client is None and any(
            self._registry.get(tool.name) is not None for tool in self._tool_types
        ):
            raise CalendarError("Зарегистрирован другой набор инструментов Google Calendar.")

    def activate(self, client: GoogleCalendar) -> None:
        self.check_tool_names()
        zone = ZoneInfo(self.settings.reminder_timezone)
        self.deactivate()
        for tool in self._tool_types:
            self._registry.register(tool(client, zone))
        self.client = client

    def deactivate(self) -> None:
        if self.client is not None:
            for tool in self._tool_types:
                self._registry.unregister(tool.name)
            self.client = None
