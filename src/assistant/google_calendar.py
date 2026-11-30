from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Literal, Self
from unicodedata import category
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx
from pydantic import AwareDatetime, BaseModel, Field, SecretStr, ValidationError, model_validator

from assistant.config import Settings
from assistant.core.contracts import ToolError
from assistant.core.models import SecretBox

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
SCOPES = (
    "https://www.googleapis.com/auth/calendar.events.owned",
    "https://www.googleapis.com/auth/calendar.freebusy",
)
_API = "https://www.googleapis.com/calendar/v3"
_EVENTS = "/calendars/primary/events"
_EVENT_FIELDS = (
    "id,etag,summary,start,end,status,recurrence,recurringEventId,organizer(self),attendees(self)"
)
Cancellation = Literal["cancel", "notify", "remove"]
Frequency = Literal["daily", "weekly", "monthly", "yearly"]
Weekday = Literal["MO", "TU", "WE", "TH", "FR", "SA", "SU"]

_WEEKDAYS: dict[Weekday, str] = {
    "MO": "пн",
    "TU": "вт",
    "WE": "ср",
    "TH": "чт",
    "FR": "пт",
    "SA": "сб",
    "SU": "вс",
}
_FREQUENCIES: dict[Frequency, tuple[str, str]] = {
    "daily": ("ежедневно", "дн."),
    "weekly": ("еженедельно", "нед."),
    "monthly": ("ежемесячно", "мес."),
    "yearly": ("ежегодно", "г."),
}


class CalendarError(ToolError):
    pass


class CalendarRecurrence(BaseModel):
    frequency: Frequency
    interval: int = Field(default=1, ge=1, le=999)
    weekdays: list[Weekday] = Field(
        default_factory=list[Weekday], max_length=7, description="Дни недели только для weekly."
    )
    count: int | None = Field(
        default=None, ge=2, description="Количество событий, включая первое. Вместо until."
    )
    until: date | None = Field(
        default=None, description="Последняя дата, до которой повторять включительно. Вместо count."
    )

    @model_validator(mode="after")
    def validate_pattern(self) -> Self:
        if self.weekdays and self.frequency != "weekly":
            raise ValueError("Дни недели можно указать только для еженедельного повторения.")
        if self.count is not None and self.until is not None:
            raise ValueError("Укажите число событий или конечную дату.")
        return self

    def rule(self, first: datetime, zone: ZoneInfo) -> str:
        local = first.astimezone(zone)
        parts = [f"FREQ={self.frequency.upper()}"]
        if self.interval != 1:
            parts.append(f"INTERVAL={self.interval}")
        if self.weekdays:
            if tuple(_WEEKDAYS)[local.weekday()] not in self.weekdays:
                raise CalendarError(
                    "Дата первого события должна совпадать с одним из дней повтора."
                )
            days = ",".join(day for day in _WEEKDAYS if day in self.weekdays)
            parts.append(f"BYDAY={days}")
        if self.count is not None:
            parts.append(f"COUNT={self.count}")
        if self.until is not None:
            if self.until < local.date():
                raise CalendarError("Повторение не может закончиться раньше первого события.")
            cutoff = datetime.combine(self.until, time(23, 59, 59), tzinfo=zone).astimezone(UTC)
            parts.append(f"UNTIL={cutoff:%Y%m%dT%H%M%SZ}")
        return "RRULE:" + ";".join(parts)

    def describe(self) -> str:
        frequency, unit = _FREQUENCIES[self.frequency]
        description = frequency if self.interval == 1 else f"с интервалом {self.interval} {unit}"
        if self.weekdays:
            description += (
                f" ({', '.join(_WEEKDAYS[day] for day in _WEEKDAYS if day in self.weekdays)})"
            )
        if self.count is not None:
            description += f", всего {self.count}"
        if self.until is not None:
            description += f", до {self.until:%d.%m.%Y} включительно"
        return f"Повтор — {description}"


@dataclass(frozen=True)
class CalendarCredentials:
    client_id: str
    client_secret: SecretStr
    token_file: Path
    secrets: SecretBox

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        client_id = settings.google_calendar_client_id
        client_secret = settings.google_calendar_client_secret
        secret_key = settings.secret_key
        if not client_id or not client_secret or not client_secret.get_secret_value():
            raise CalendarError("Добавьте OAuth-клиент Google через команду /calendar в консоли.")
        if not secret_key or not secret_key.get_secret_value():
            raise CalendarError("Задайте ASSISTANT_SECRET_KEY для шифрования токена календаря.")
        return cls(
            client_id,
            client_secret,
            calendar_token_file(settings),
            SecretBox(secret_key.get_secret_value()),
        )

    def load(self) -> str:
        try:
            return self.secrets.decrypt(self.token_file.read_text(encoding="ascii").strip())
        except (OSError, ValueError) as exc:
            raise CalendarError(
                "Подключите Google Calendar заново через /calendar connect."
            ) from exc

    def save(self, token: str) -> None:
        self.token_file.parent.mkdir(parents=True, exist_ok=True)
        encrypted = self.secrets.encrypt(token).encode("ascii")
        temporary = NamedTemporaryFile(dir=self.token_file.parent, suffix=".key", delete=False)
        path = Path(temporary.name)
        try:
            with temporary:
                temporary.write(encrypted)
            path.replace(self.token_file)
        finally:
            path.unlink(missing_ok=True)


def calendar_token_file(settings: Settings) -> Path:
    return settings.resolved_data_dir() / "credentials.google_calendar.key"


class TokenResponse(BaseModel):
    access_token: SecretStr
    expires_in: int = Field(gt=0)
    refresh_token: SecretStr | None = None
    scope: str | None = None


async def request_token(
    client: httpx.AsyncClient, credentials: CalendarCredentials, **form: str
) -> TokenResponse:
    try:
        response = await client.post(
            TOKEN_URL,
            data={
                "client_id": credentials.client_id,
                "client_secret": credentials.client_secret.get_secret_value(),
                **form,
            },
        )
    except httpx.RequestError as exc:
        raise CalendarError("Сервис авторизации Google недоступен. Попробуйте позже.") from exc
    if response.status_code in {400, 401, 403}:
        raise CalendarError(
            "Google отклонил авторизацию. Проверьте настройки и подключите календарь заново."
        )
    if not response.is_success:
        raise CalendarError("Сервис авторизации Google недоступен. Попробуйте позже.")
    try:
        return TokenResponse.model_validate_json(response.content)
    except ValidationError as exc:
        raise CalendarError("Google вернул неполные данные авторизации.") from exc


class _Participant(BaseModel):
    self: bool = False


class EventTime(BaseModel):
    date_time: AwareDatetime | None = Field(default=None, alias="dateTime")
    day: date | None = Field(default=None, alias="date")
    timezone: str | None = Field(default=None, alias="timeZone")

    def value(self) -> date | datetime:
        if self.date_time is not None:
            return self.date_time
        if self.day is not None:
            return self.day
        raise CalendarError("Google вернул событие без времени.")


class CalendarEvent(BaseModel):
    id: str
    etag: str
    summary: str = ""
    start: EventTime
    end: EventTime
    status: str = "confirmed"
    recurrence: list[str] = Field(default_factory=list)
    recurring_event_id: str | None = Field(default=None, alias="recurringEventId")
    organizer: _Participant | None = None
    attendees: list[_Participant] = Field(default_factory=list[_Participant])

    @property
    def title(self) -> str:
        name = " ".join(self.summary.split())
        visible = "".join(char for char in name if category(char) not in {"Cc", "Cf"})
        return visible[:200].strip() or "Без названия"

    @property
    def cancellation(self) -> Cancellation:
        if self.organizer is None or not self.organizer.self:
            return "remove"
        return "notify" if any(not guest.self for guest in self.attendees) else "cancel"


class _EventPage(BaseModel):
    items: list[CalendarEvent] = Field(default_factory=list[CalendarEvent])
    next_page_token: str | None = Field(default=None, alias="nextPageToken")


class BusyPeriod(BaseModel):
    start: AwareDatetime
    end: AwareDatetime


class _CalendarBusy(BaseModel):
    busy: list[BusyPeriod] = Field(default_factory=list[BusyPeriod])
    errors: list[dict[str, str]] = Field(default_factory=list[dict[str, str]])


class _FreeBusy(BaseModel):
    calendars: dict[str, _CalendarBusy]


class GoogleCalendar:
    def __init__(
        self, credentials: CalendarCredentials, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._credentials = credentials
        self._transport = transport
        self._lock = asyncio.Lock()
        self._access_token = ""
        self._expires_at = 0.0

    async def _token(self, client: httpx.AsyncClient, rejected: str = "") -> str:
        async with self._lock:
            if not self._credentials.token_file.is_file():
                raise CalendarError("Календарь отключён. Подключите его через /calendar connect.")
            if (
                self._access_token
                and self._access_token != rejected
                and monotonic() < self._expires_at
            ):
                return self._access_token
            token = await request_token(
                client,
                self._credentials,
                grant_type="refresh_token",
                refresh_token=self._credentials.load(),
            )
            self._access_token = token.access_token.get_secret_value()
            self._expires_at = monotonic() + max(0, token.expires_in - 60)
            return self._access_token

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str | int | bool] | None = None,
        body: dict[str, object] | None = None,
        etag: str | None = None,
    ) -> httpx.Response:
        try:
            async with httpx.AsyncClient(transport=self._transport, timeout=15) as client:
                token = await self._token(client)
                headers = {"Authorization": f"Bearer {token}"}
                if etag is not None:
                    headers["If-Match"] = etag
                response = await client.request(
                    method, _API + path, params=params, json=body, headers=headers
                )
                if response.status_code == 401:
                    token = await self._token(client, rejected=token)
                    headers["Authorization"] = f"Bearer {token}"
                    response = await client.request(
                        method, _API + path, params=params, json=body, headers=headers
                    )
                return response
        except httpx.RequestError as exc:
            raise CalendarError(
                "Не удалось получить ответ от Google Calendar. Проверьте календарь."
            ) from exc

    async def events(self, start: datetime, end: datetime, page_token: str | None) -> _EventPage:
        params: dict[str, str | int | bool] = {
            "timeMin": start.isoformat(),
            "timeMax": end.isoformat(),
            "singleEvents": True,
            "orderBy": "startTime",
            "maxResults": 25,
            "fields": f"nextPageToken,items({_EVENT_FIELDS})",
        }
        if page_token:
            params["pageToken"] = page_token
        return _decode(await self._request("GET", _EVENTS, params=params), _EventPage)

    async def busy(self, start: datetime, end: datetime) -> list[BusyPeriod]:
        response = await self._request(
            "POST",
            "/freeBusy",
            body={
                "timeMin": start.isoformat(),
                "timeMax": end.isoformat(),
                "items": [{"id": "primary"}],
            },
        )
        calendars = _decode(response, _FreeBusy).calendars
        if len(calendars) != 1:
            raise CalendarError("Google не вернул занятость основного календаря.")
        calendar = next(iter(calendars.values()))
        if calendar.errors:
            raise CalendarError("Не удалось проверить занятость основного календаря.")
        return calendar.busy

    async def event(self, event_id: str) -> CalendarEvent:
        return _decode(
            await self._request("GET", _event_path(event_id), params={"fields": _EVENT_FIELDS}),
            CalendarEvent,
        )

    async def create(
        self,
        task_id: str,
        title: str,
        start: datetime,
        end: datetime,
        *,
        zone: ZoneInfo,
        recurrence: CalendarRecurrence | None = None,
    ) -> CalendarEvent:
        start_time = {"dateTime": start.isoformat()}
        end_time = {"dateTime": end.isoformat()}
        identity = f"{task_id}\0{title}\0{start.isoformat()}\0{end.isoformat()}"
        rules: list[str] = []
        if recurrence is not None:
            rules.append(recurrence.rule(start, zone))
            identity += f"\0{zone.key}\0{rules[0]}"
            start_time = {"dateTime": start.astimezone(zone).isoformat(), "timeZone": zone.key}
            end_time = {"dateTime": end.astimezone(zone).isoformat(), "timeZone": zone.key}
        event_id = hashlib.sha256(identity.encode()).hexdigest()
        body: dict[str, object] = {
            "id": event_id,
            "summary": title,
            "start": start_time,
            "end": end_time,
        }
        if rules:
            body["recurrence"] = rules
        response = await self._request("POST", _EVENTS, params={"fields": _EVENT_FIELDS}, body=body)
        if response.status_code == 409:
            event = await self.event(event_id)
            if (
                event.status != "cancelled"
                and event.summary == title
                and event.start.value() == start
                and event.end.value() == end
                and _same_rules(event.recurrence, rules)
                and (not rules or event.start.timezone == zone.key)
            ):
                return event
            raise CalendarError("Запись с этим идентификатором уже существует и отличается.")
        return _decode(response, CalendarEvent)

    async def cancel(self, event: CalendarEvent) -> None:
        occurrence = event.recurring_event_id is not None
        response = await self._request(
            "PATCH" if occurrence else "DELETE",
            _event_path(event.id),
            params={"sendUpdates": "all" if event.cancellation == "notify" else "none"},
            body={"status": "cancelled"} if occurrence else None,
            etag=event.etag,
        )
        if response.status_code != 410:
            _check(response)


def _same_rules(actual: list[str], expected: list[str]) -> bool:
    def normalized(rules: list[str]) -> list[list[str]]:
        return [
            sorted(set(rule.upper().removeprefix("RRULE:").split(";")) - {"INTERVAL=1", "WKST=MO"})
            for rule in rules
        ]

    return normalized(actual) == normalized(expected)


def _event_path(event_id: str) -> str:
    if event_id in {".", ".."}:
        raise CalendarError("Выберите событие из расписания.")
    return f"{_EVENTS}/{quote(event_id, safe='')}"


def _decode[T: BaseModel](response: httpx.Response, model: type[T]) -> T:
    _check(response)
    try:
        return model.model_validate_json(response.content)
    except ValidationError as exc:
        raise CalendarError("Google вернул неполные данные календаря.") from exc


def _check(response: httpx.Response) -> None:
    if response.is_success:
        return
    messages = {
        400: "Google Calendar не принял параметры запроса.",
        401: "Подключите Google Calendar заново из локальной консоли.",
        403: "У приложения нет доступа к этому действию в Google Calendar.",
        404: "Календарь или событие не найдено.",
        410: "Событие уже удалено из календаря.",
        412: "Событие изменилось. Обновите расписание и подтвердите отмену заново.",
        429: "Google ограничил частоту запросов. Попробуйте чуть позже.",
    }
    raise CalendarError(messages.get(response.status_code, "Google Calendar временно недоступен."))
