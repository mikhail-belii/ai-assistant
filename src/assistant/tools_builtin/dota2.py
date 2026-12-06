from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal, Self
from unicodedata import category

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

from assistant.core.contracts import Tool, ToolContext, ToolError, ToolResult
from assistant.observability.redaction import mask_secrets
from assistant.pandascore import JsonObject, PandaScoreClient
from assistant.tools_builtin.web_safety import BLOCKED_QUERY, HIDDEN_SOURCE, WebSafetyPolicy

_SOURCE_URL = "https://www.pandascore.co/"
_Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
_WINDOW = timedelta(days=31)
_STATUSES = {"upcoming": "not_started", "live": "running", "finished": "finished"}


class _Dota2Args(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tournament: _Name | None = Field(default=None, description="Название турнира или серии.")
    limit: int = Field(default=10, ge=1, le=20)


class _MatchArgs(_Dota2Args):
    team: _Name | None = None
    status: Literal["upcoming", "live", "finished", "all"] = "upcoming"
    start: AwareDatetime | None = Field(default=None, description="Начало, ISO 8601 с поясом.")
    end: AwareDatetime | None = Field(default=None, description="Конец, ISO 8601 с поясом.")

    @model_validator(mode="after")
    def _time_range(self) -> Self:
        if self.start is not None and self.end is not None:
            if not timedelta(0) < self.end - self.start <= _WINDOW:
                raise ValueError("Период должен быть больше нуля и не превышать 31 день.")
        return self

    def time_range(self, now: datetime) -> tuple[datetime, datetime]:
        if self.start is not None:
            return self.start, self.end or self.start + _WINDOW
        if self.end is not None:
            return self.end - _WINDOW, self.end
        if self.status == "finished":
            return now - _WINDOW, now
        if self.status in {"live", "all"}:
            return now - timedelta(days=1), now + timedelta(days=30)
        return now, now + _WINDOW


def _object(value: JsonValue) -> JsonObject:
    return value if isinstance(value, dict) else {}


def _objects(value: JsonValue) -> list[JsonObject]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _opponents(row: JsonObject) -> list[JsonObject]:
    return [_object(item.get("opponent")) for item in _objects(row.get("opponents"))[:2]]


def _matches_name(query: str | None, names: list[JsonValue]) -> bool:
    if query is None:
        return True
    name = " ".join(query.casefold().split())
    return any(
        name in " ".join(value.casefold().split()) for value in names if isinstance(value, str)
    )


def _event_names(event: JsonObject, league: JsonObject, series: JsonObject) -> list[JsonValue]:
    names = [league.get("name"), series.get("full_name") or series.get("name"), event.get("name")]
    combined = " ".join(name for name in names if isinstance(name, str))
    return [*names, combined]


def _dota2(row: JsonObject) -> bool:
    game = row.get("videogame")
    return game is None or game == "dota2" or _object(game).get("slug") == "dota2"


class _Dota2Tool[ArgsT: _Dota2Args](Tool[ArgsT]):
    def __init__(self, client: PandaScoreClient, safety: WebSafetyPolicy) -> None:
        self._client = client
        self._safety = safety

    def _check(self, *terms: str | None) -> None:
        for term in terms:
            if term and (not self._safety.permits_query(term) or mask_secrets(term) != term):
                raise ToolError(BLOCKED_QUERY)
        if not self._safety.permits_url(_SOURCE_URL):
            raise ToolError(HIDDEN_SOURCE)

    def _text(self, value: JsonValue) -> str | None:
        if not isinstance(value, str):
            return None
        visible = "".join(char for char in value if category(char) not in {"Cc", "Cf"})
        return self._safety.clean_text(mask_secrets(visible))[:160] or None

    def _event(self, event: JsonObject, league: JsonObject, series: JsonObject) -> JsonObject:
        return {
            "id": event.get("id") if isinstance(event.get("id"), int) else None,
            "name": self._text(event.get("name")),
            "league": self._text(league.get("name")),
            "series": self._text(series.get("full_name") or series.get("name")),
            "begin_at": self._text(event.get("begin_at")),
            "end_at": self._text(event.get("end_at")),
            "tier": self._text(event.get("tier")),
            "prizepool": self._text(event.get("prizepool")),
        }

    def _result(self, collection: str, rows: list[JsonObject], partial: bool) -> ToolResult:
        return ToolResult(
            content=json.dumps(
                {
                    "source": {"name": "PandaScore", "url": _SOURCE_URL},
                    "partial": partial,
                    collection: rows,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )


class ListDota2MatchesTool(_Dota2Tool[_MatchArgs]):
    name = "list_dota2_matches"
    description = (
        "Расписание и результаты Dota 2 из PandaScore. Для ближайших матчей и турниров "
        "можно вызвать без фильтров. Если нужен период, передай время с часовым поясом. "
        "Можно уточнить команду, турнир и статус."
    )
    args_model = _MatchArgs

    async def run(self, args: _MatchArgs, ctx: ToolContext) -> ToolResult:
        self._check(args.team, args.tournament)
        start, end = args.time_range(datetime.now(UTC))
        window = ",".join(
            value.astimezone(UTC).isoformat(timespec="seconds") for value in (start, end)
        )
        query: JsonObject = {
            "range_begin_at": window,
            "sort": "-begin_at" if args.status == "finished" else "begin_at",
        }
        status = _STATUSES.get(args.status)
        if status:
            query["filter_status"] = status

        def accept(row: JsonObject) -> bool:
            if not _dota2(row) or (status is not None and row.get("status") != status):
                return False
            names = [team.get(key) for team in _opponents(row) for key in ("name", "acronym")]
            return _matches_name(args.team, names) and _matches_name(
                args.tournament,
                _event_names(
                    _object(row.get("tournament")),
                    _object(row.get("league")),
                    _object(row.get("serie")),
                ),
            )

        rows, partial = await self._client.collect(
            "pandascore_matches", query, limit=args.limit, accept=accept
        )
        return self._result("matches", [self._match(row) for row in rows], partial)

    def _match(self, row: JsonObject) -> JsonObject:
        status = self._text(row.get("status"))
        results = _objects(row.get("results")) if status in {"finished", "running"} else []
        scores: dict[int, int] = {}
        for result in results:
            team_id, score = result.get("team_id"), result.get("score")
            if isinstance(team_id, int) and isinstance(score, int):
                scores[team_id] = score
        teams: list[JsonValue] = []
        winner = None
        for team in _opponents(row):
            team_id = team.get("id")
            if isinstance(team_id, int):
                name = self._text(team.get("name"))
                teams.append({"name": name, "score": scores.get(team_id)})
                if status == "finished" and team_id == row.get("winner_id"):
                    winner = name
        return {
            "name": self._text(row.get("name")),
            "status": status,
            "begin_at": self._text(row.get("begin_at")),
            "number_of_games": row.get("number_of_games")
            if isinstance(row.get("number_of_games"), int)
            else None,
            "match_type": self._text(row.get("match_type")),
            "tournament": self._event(
                _object(row.get("tournament")),
                _object(row.get("league")),
                _object(row.get("serie")),
            ),
            "teams": teams,
            "winner": winner,
        }


class ListDota2TournamentsTool(_Dota2Tool[_Dota2Args]):
    name = "list_dota2_tournaments"
    description = (
        "Каталог турниров Dota 2 из PandaScore с датами, серией, этапом и призовым фондом "
        "при наличии. Можно уточнить название. Для актуального расписания используй "
        "list_dota2_matches."
    )
    args_model = _Dota2Args

    async def run(self, args: _Dota2Args, ctx: ToolContext) -> ToolResult:
        self._check(args.tournament)

        def accept(row: JsonObject) -> bool:
            return _dota2(row) and _matches_name(
                args.tournament,
                _event_names(row, _object(row.get("league")), _object(row.get("serie"))),
            )

        rows, partial = await self._client.collect(
            "pandascore_tournaments", {}, limit=args.limit, accept=accept
        )
        tournaments: list[JsonObject] = [
            {
                **self._event(row, _object(row.get("league")), _object(row.get("serie"))),
                "teams": [self._text(team.get("name")) for team in _objects(row.get("teams"))[:24]],
            }
            for row in rows
        ]
        return self._result("tournaments", tournaments, partial)


def dota2_tools(client: PandaScoreClient, safety: WebSafetyPolicy) -> list[Tool[Any]]:
    return [ListDota2MatchesTool(client, safety), ListDota2TournamentsTool(client, safety)]
