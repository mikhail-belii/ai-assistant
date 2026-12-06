from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal, Self
from unicodedata import category
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

from assistant.core.contracts import Tool, ToolContext, ToolError, ToolResult
from assistant.espn import EspnClient, JsonObject
from assistant.observability.redaction import mask_secrets
from assistant.tools_builtin.web_safety import BLOCKED_QUERY, HIDDEN_SOURCE, WebSafetyPolicy

_SOURCE_URL = "https://www.espn.com/"
_Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:[.-][a-z0-9]+)*$", max_length=50)]
_TeamName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
_STAT_KEYS = {"gamesPlayed", "wins", "losses", "ties", "draws", "points", "winPercent", "rank"}
_STATUS = {"pre": "upcoming", "in": "live", "post": "finished"}
_SCHEDULE_CHANGES = {
    "STATUS_POSTPONED": "postponed",
    "STATUS_CANCELED": "canceled",
    "STATUS_CANCELLED": "canceled",
    "STATUS_DELAYED": "delayed",
    "STATUS_SUSPENDED": "suspended",
    "STATUS_ABANDONED": "abandoned",
}


class _LeagueArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sport: _Slug = Field(
        description="Вид спорта ESPN, например soccer, basketball, hockey, football."
    )
    league: _Slug = Field(
        description="Код лиги ESPN, например eng.1, esp.1, uefa.champions, nba, nhl, nfl."
    )


class _EventsArgs(_LeagueArgs):
    start_date: date | None = Field(default=None, description="Начало периода, YYYY-MM-DD.")
    end_date: date | None = Field(
        default=None, description="Последняя дата включительно, YYYY-MM-DD."
    )
    status: Literal["upcoming", "live", "finished", "all"] = "upcoming"
    team: _TeamName | None = Field(default=None, description="Название команды как в ESPN.")
    limit: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_range(self) -> Self:
        if self.start_date and self.end_date:
            if not 0 <= (self.end_date - self.start_date).days < 14:
                raise ValueError("Укажи диапазон от 1 до 14 календарных дней.")
        return self

    def date_range(self, today: date) -> tuple[date, date]:
        if self.start_date or self.end_date:
            first = self.start_date or self.end_date or today
            return first, self.end_date or first
        if self.status == "finished":
            return today - timedelta(days=6), today
        if self.status == "upcoming":
            return today, today + timedelta(days=6)
        return today, today


class _StandingsArgs(_LeagueArgs):
    season: int | None = Field(default=None, ge=1900, le=2100, description="Год сезона ESPN.")
    limit: int = Field(default=20, ge=1, le=50)


def _object(value: JsonValue) -> JsonObject:
    return value if isinstance(value, dict) else {}


def _objects(value: JsonValue) -> list[JsonObject]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _start(value: JsonValue) -> datetime | None:
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        instant = datetime.fromisoformat(value)
        return instant.astimezone(UTC) if instant.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


class _EspnTool[ArgsT: _LeagueArgs](Tool[ArgsT]):
    def __init__(self, client: EspnClient, safety: WebSafetyPolicy) -> None:
        self._client = client
        self._safety = safety

    def _check(self, term: str | None = None) -> None:
        if term and (not self._safety.permits_query(term) or mask_secrets(term) != term):
            raise ToolError(BLOCKED_QUERY)
        if not self._safety.permits_url(_SOURCE_URL):
            raise ToolError(HIDDEN_SOURCE)

    def _text(self, value: JsonValue) -> str | None:
        if not isinstance(value, str):
            return None
        visible = "".join(char for char in value[:320] if category(char) not in {"Cc", "Cf"})
        return self._safety.clean_text(mask_secrets(visible))[:160] or None

    def _result(
        self,
        args: _LeagueArgs,
        collection: str,
        rows: list[JsonObject],
        limit: int,
        *,
        incomplete: bool = False,
        **metadata: str,
    ) -> ToolResult:
        return ToolResult(
            content=json.dumps(
                {
                    "source": {"name": "ESPN", "url": _SOURCE_URL},
                    "sport": args.sport,
                    "league": args.league,
                    "partial": incomplete or len(rows) > limit,
                    **metadata,
                    collection: rows[:limit],
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )


class ListSportsEventsTool(_EspnTool[_EventsArgs]):
    name = "list_sports_events"
    description = (
        "Расписание, текущие счета и результаты спортивных событий из ESPN MCP. "
        "Укажи вид спорта и лигу ESPN. Период до 14 дней. Для матчей команды "
        "передай её название как в ESPN. Статусы upcoming, live, finished или all."
    )
    args_model = _EventsArgs

    def __init__(self, client: EspnClient, safety: WebSafetyPolicy, timezone: ZoneInfo) -> None:
        super().__init__(client, safety)
        self._timezone = timezone

    async def run(self, args: _EventsArgs, ctx: ToolContext) -> ToolResult:
        self._check(args.team)
        first, last = args.date_range(datetime.now(self._timezone).date())
        # A local calendar day can overlap two scoreboard days in ESPN's timezone.
        first_board = max(first.toordinal() - 1, date.min.toordinal())
        last_board = min(last.toordinal() + 1, date.max.toordinal())
        dates = [date.fromordinal(day) for day in range(first_board, last_board + 1)]
        boards, incomplete = await self._client.scoreboards(args.sport, args.league, dates)
        events: list[JsonObject] = []
        seen: set[str] = set()
        for board in boards:
            for event in _objects(board.get("events")):
                for competition in _objects(event.get("competitions")) or [event]:
                    row = self._event(event, competition, args, first, last)
                    if row is None:
                        continue
                    identifier = competition.get("id")
                    if isinstance(identifier, str):
                        if identifier in seen:
                            continue
                        seen.add(identifier)
                    events.append(row)
        events.sort(key=_event_time, reverse=args.status == "finished")
        return self._result(
            args,
            "events",
            events,
            args.limit,
            incomplete=incomplete,
            start_date=first.isoformat(),
            end_date=last.isoformat(),
        )

    def _event(
        self, event: JsonObject, competition: JsonObject, args: _EventsArgs, first: date, last: date
    ) -> JsonObject | None:
        instant = _start(competition.get("date") or event.get("date"))
        raw_status = _object(competition.get("status") or event.get("status"))
        kind = _object(raw_status.get("type"))
        status = _SCHEDULE_CHANGES.get(str(kind.get("name"))) or _STATUS.get(
            str(kind.get("state")), "unknown"
        )
        if instant is None or not first <= instant.astimezone(self._timezone).date() <= last:
            return None
        if args.status != "all" and status != args.status:
            return None
        competitors = _objects(competition.get("competitors"))
        if args.team and not _matches_team(args.team, competitors):
            return None
        return {
            "name": self._text(competition.get("name") or event.get("name")),
            "start": instant.isoformat(),
            "status": status,
            "participants": [self._participant(item, status) for item in competitors[:8]],
            "url": self._event_url(event.get("links")),
        }

    def _participant(self, item: JsonObject, status: str) -> JsonObject:
        participant = _object(item.get("team") or item.get("athlete"))
        raw_score = item.get("score")
        score = _object(raw_score).get("displayValue") if isinstance(raw_score, dict) else raw_score
        return {
            "name": self._text(participant.get("displayName") or participant.get("fullName")),
            "score": self._text(str(score))
            if score is not None and status in {"live", "finished"}
            else None,
            "winner": item.get("winner") is True if status == "finished" else None,
        }

    def _event_url(self, links: JsonValue) -> str | None:
        for item in _objects(links):
            href = item.get("href")
            if not isinstance(href, str) or len(href) > 500:
                continue
            try:
                url = urlsplit(href)
            except ValueError:
                continue
            if (
                url.scheme == "https"
                and url.netloc in {"www.espn.com", "espn.com"}
                and re.fullmatch(r"/[a-zA-Z0-9._/-]+", url.path)
                and ".." not in url.path
            ):
                clean_url = f"https://{url.netloc}{url.path}"
                if self._safety.permits_url(clean_url):
                    return clean_url
        return None


def _event_time(row: JsonObject) -> str:
    return str(row["start"])


def _matches_team(query: str, competitors: list[JsonObject]) -> bool:
    name = " ".join(query.casefold().split())
    for item in competitors:
        team = _object(item.get("team") or item.get("athlete"))
        abbreviation = team.get("abbreviation")
        if isinstance(abbreviation, str) and name == abbreviation.casefold():
            return True
        for key in ("displayName", "shortDisplayName", "fullName", "name"):
            candidate = team.get(key)
            if isinstance(candidate, str) and name in " ".join(candidate.casefold().split()):
                return True
    return False


class GetSportsStandingsTool(_EspnTool[_StandingsArgs]):
    name = "get_sports_standings"
    description = (
        "Турнирная таблица лиги из ESPN MCP. Укажи вид спорта, лигу и при необходимости год."
    )
    args_model = _StandingsArgs

    async def run(self, args: _StandingsArgs, ctx: ToolContext) -> ToolResult:
        self._check()
        query: JsonObject = {"sport": args.sport, "league": args.league}
        if args.season is not None:
            query["season"] = args.season
        data = await self._client.fetch("espn_standings", query)
        if not any(key in data for key in ("children", "standings", "entries")):
            raise ToolError("ESPN не вернул турнирную таблицу для этой лиги или сезона.")
        rows: list[JsonObject] = []
        for group, entry in _standings(data):
            team = self._text(_object(entry.get("team")).get("displayName"))
            if team is None:
                continue
            stats: JsonObject = {}
            for stat in _objects(entry.get("stats")):
                key, value = stat.get("name"), stat.get("value")
                if isinstance(key, str) and key in _STAT_KEYS and type(value) in (int, float):
                    stats[key] = value
            rows.append({"group": self._text(group), "team": team, "stats": stats})
            if len(rows) > args.limit:
                break
        return self._result(args, "standings", rows, args.limit)


def _standings(group: JsonObject, depth: int = 0) -> Iterator[tuple[JsonValue, JsonObject]]:
    entries = _object(group.get("standings")).get("entries", group.get("entries"))
    for entry in _objects(entries):
        yield group.get("name"), entry
    if depth < 5:
        for child in _objects(group.get("children")):
            yield from _standings(child, depth + 1)


def sports_tools(
    client: EspnClient, safety: WebSafetyPolicy, timezone: ZoneInfo
) -> list[Tool[Any]]:
    return [ListSportsEventsTool(client, safety, timezone), GetSportsStandingsTool(client, safety)]
