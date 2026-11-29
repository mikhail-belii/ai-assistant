from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid5
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, StringConstraints

from assistant.core.contracts import RiskLevel, Tool, ToolContext, ToolError, ToolResult
from assistant.reminders import Channel, Reminder, ReminderService, Repeat, ScheduledDelivery

_PAGE_SIZE = 10
_CHANNEL_LABELS: dict[Channel, str] = {"console": "в консоль", "telegram": "в Telegram"}
_REPEAT_LABELS = {
    "once": "Без повтора",
    "daily": "Повтор — каждый день",
    "weekly": "Повтор — каждую неделю",
    "monthly": "Повтор — каждый месяц",
}


def _require_owner(ctx: ToolContext) -> None:
    if ctx.task.source != "owner":
        raise ToolError("Управлять напоминаниями может только владелец.")


class CreateReminderArgs(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    at: str | None = Field(
        default=None, description="Дата и время первого уведомления, ISO 8601 с T или пробелом"
    )
    delay_seconds: int | None = Field(
        default=None,
        ge=1,
        le=3_155_760_000,
        description="Через сколько секунд отправить первое уведомление. Вместо at.",
    )
    timezone: str | None = Field(
        default=None, description="Часовой пояс IANA, если пользователь указал его явно"
    )
    repeat: Repeat = "once"
    interval_minutes: int | None = Field(
        default=None, ge=1, le=52_596_000, description="Шаг в минутах, только для repeat=interval"
    )
    channel: Channel | Literal["both"] | None = Field(
        default=None,
        description="console, telegram или both. Без явного выбора — канал запроса.",
    )


class CreateReminderTool(Tool[CreateReminderArgs]):
    name = "create_reminder"
    description = (
        "Запланировать напоминание владельцу по его просьбе. Передай сообщение, время at "
        "или delay_seconds и периодичность. Канал указывай только по просьбе владельца: "
        "console, telegram или both. Если время или шаг повторения неясны, сначала уточни."
    )
    args_model = CreateReminderArgs
    risk = RiskLevel.WRITE

    def __init__(self, service: ReminderService) -> None:
        self._service = service

    async def run(self, args: CreateReminderArgs, ctx: ToolContext) -> ToolResult:
        _require_owner(ctx)
        choice = args.channel or ("telegram" if ctx.task.interface == "telegram" else "console")
        channels: tuple[Channel, ...] = ("console", "telegram") if choice == "both" else (choice,)
        unavailable = [channel for channel in channels if channel not in self._service.deliveries]
        if unavailable:
            raise ToolError(f"Канал {', '.join(unavailable)} не настроен. Укажи доступный канал.")
        if (args.at is None) == (args.delay_seconds is None):
            raise ToolError("Укажи одно из двух: at или delay_seconds.")
        if (args.repeat == "interval") != (args.interval_minutes is not None):
            raise ToolError(
                "Для режима interval укажи interval_minutes. В других режимах он не нужен."
            )
        try:
            zone = ZoneInfo(args.timezone) if args.timezone else self._service.timezone
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise ToolError("Укажи действующий часовой пояс IANA, например Asia/Tomsk.") from exc

        now = datetime.now(UTC)
        starts_at = _starts_at(args, now, zone)
        if starts_at <= now:
            raise ToolError("Время первого напоминания должно быть в будущем.")
        resolved = args.model_copy(update={"channel": choice})
        reminder = Reminder(
            id=uuid5(NAMESPACE_URL, f"{ctx.task.id}:{resolved.model_dump_json()}").hex[:12],
            message=args.message,
            channel=channels[0],
            starts_at=starts_at,
            timezone=zone.key,
            repeat=args.repeat,
            interval_minutes=args.interval_minutes,
        )
        deliveries = await self._service.add(reminder, channels)
        if not deliveries:
            raise ToolError("Уже существует напоминание для другой конфигурации доставки.")
        return ToolResult.ok(_confirmation(deliveries))


def _confirmation(deliveries: list[ScheduledDelivery]) -> str:
    reminder, _ = deliveries[0]
    zone = ZoneInfo(reminder.timezone)
    channels_by_time: dict[datetime, list[str]] = {}
    for item, next_at in deliveries:
        channels_by_time.setdefault(next_at, []).append(_CHANNEL_LABELS[item.channel])

    lines = ["Напоминание запланировано", f"«{reminder.message}»"]
    for next_at, channels in channels_by_time.items():
        local = next_at.astimezone(zone)
        time = local.strftime("%H:%M:%S" if local.second else "%H:%M")
        lines.append(f"{local:%d.%m.%Y} в {time} — {' и '.join(channels)}")
    if reminder.repeat == "interval":
        lines.append(f"Повтор с интервалом {reminder.interval_minutes} мин.")
    else:
        lines.append(_REPEAT_LABELS[reminder.repeat])
    return "\n".join(lines)


def _describe(deliveries: list[ScheduledDelivery]) -> dict[str, object]:
    reminder, next_at = deliveries[0]
    result: dict[str, object] = dict(reminder.describe(next_at))
    if len(deliveries) > 1:
        result["channel"] = "both"
        result["deliveries"] = {
            item.channel: item.describe(at)["next_at"] for item, at in deliveries
        }
    return result


def _starts_at(args: CreateReminderArgs, now: datetime, zone: ZoneInfo) -> datetime:
    if args.delay_seconds is not None:
        return now + timedelta(seconds=args.delay_seconds)
    assert args.at is not None
    try:
        if len(args.at.strip()) <= 10:
            raise ValueError("Missing time")
        value = datetime.fromisoformat(args.at)
        if value.tzinfo is None:
            local = value.replace(tzinfo=zone)
            if local.astimezone(UTC).astimezone(zone).replace(tzinfo=None) != value:
                raise ToolError("Такого местного времени нет из-за перевода часов. Укажи другое.")
            value = local
        return value.astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise ToolError(
            "Укажи дату и время в формате ISO 8601, например 2026-11-26T09:00."
        ) from exc


class ListRemindersArgs(BaseModel):
    offset: int = Field(default=0, ge=0, le=1_000_000)


class ListRemindersTool(Tool[ListRemindersArgs]):
    name = "list_reminders"
    description = "Показать предстоящие напоминания владельца с их ID и временем доставки."
    args_model = ListRemindersArgs

    def __init__(self, service: ReminderService) -> None:
        self._service = service

    async def run(self, args: ListRemindersArgs, ctx: ToolContext) -> ToolResult:
        _require_owner(ctx)
        rows = await asyncio.to_thread(
            self._service.store.list, self._service.destinations, args.offset, _PAGE_SIZE + 1
        )
        return ToolResult.ok(
            json.dumps(
                {
                    "reminders": [_describe(deliveries) for deliveries in rows[:_PAGE_SIZE]],
                    "next_offset": args.offset + _PAGE_SIZE if len(rows) > _PAGE_SIZE else None,
                },
                ensure_ascii=False,
            )
        )


class CancelReminderArgs(BaseModel):
    reminder_id: str = Field(pattern=r"^[0-9a-f]{12}$", description="ID из list_reminders")


class CancelReminderTool(Tool[CancelReminderArgs]):
    name = "cancel_reminder"
    description = (
        "Отменить одно напоминание владельца вместе с его повторениями. "
        "Если ID неизвестен, сначала вызови list_reminders."
    )
    args_model = CancelReminderArgs
    risk = RiskLevel.WRITE

    def __init__(self, service: ReminderService) -> None:
        self._service = service

    async def run(self, args: CancelReminderArgs, ctx: ToolContext) -> ToolResult:
        _require_owner(ctx)
        cancelled = await asyncio.to_thread(
            self._service.store.cancel, args.reminder_id, self._service.destinations
        )
        if not cancelled:
            raise ToolError("Активное напоминание с таким ID не найдено.")
        return ToolResult.ok(f"Напоминание {args.reminder_id} отменено.")
