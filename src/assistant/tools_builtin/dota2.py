from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Self
from unicodedata import category
from urllib.parse import urlsplit

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    ValidationError,
    model_validator,
)

from assistant.core.contracts import Tool, ToolContext, ToolError, ToolResult
from assistant.liquipedia import Dota2Tool, JsonObject, LiquipediaClient
from assistant.observability.redaction import mask_secrets
from assistant.tools_builtin.web_safety import BLOCKED_QUERY, HIDDEN_SOURCE, WebSafetyPolicy

type Entity = Literal["tournament", "team"]

_LIQUIPEDIA = "https://liquipedia.net/dota2/"
_Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=100)]
_Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


class _SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: _Name
    types: list[Entity] = Field(
        default_factory=lambda: ["tournament", "team"], min_length=1, max_length=2
    )
    limit: int = Field(default=5, ge=1, le=10)


class _TournamentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_title: _Title = Field(description="Точный canonical_title из поиска Liquipedia.")


class _MatchArgs(_TournamentArgs):
    scope_type: Entity
    from_time: AwareDatetime | None = Field(default=None, alias="from")
    to_time: AwareDatetime | None = Field(default=None, alias="to")
    status: Literal["scheduled", "live", "finished", "unknown"] | None = "scheduled"
    limit: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def _time_range(self) -> Self:
        if (
            self.from_time is not None
            and self.to_time is not None
            and self.from_time > self.to_time
        ):
            raise ValueError("Начало периода должно быть раньше окончания.")
        return self


class _Envelope(BaseModel):
    ok: bool
    data: JsonObject | None
    coverage: dict[str, Literal["complete", "partial", "unavailable"]]
    source: JsonObject | None
    warnings: list[str]
    error: JsonObject | None


def _clean(value: JsonValue, safety: WebSafetyPolicy, depth: int = 0) -> JsonValue:
    if depth > 8:
        return None
    if isinstance(value, str):
        visible = "".join(char for char in value if category(char) not in {"Cc", "Cf"})
        return safety.clean_text(mask_secrets(visible))[:400]
    if isinstance(value, list):
        return [_clean(item, safety, depth + 1) for item in value[:50]]
    if isinstance(value, dict):
        cleaned: JsonObject = {}
        for key, item in value.items():
            if key == "page_url":
                if not isinstance(item, str):
                    continue
                try:
                    parts = urlsplit(item)
                except ValueError:
                    continue
                if (
                    parts.scheme != "https"
                    or parts.netloc != "liquipedia.net"
                    or not parts.path.startswith("/dota2/")
                    or not safety.permits_url(item)
                ):
                    continue
            safe_key = safety.clean_text(key)
            if safe_key:
                cleaned[safe_key] = _clean(item, safety, depth + 1)
        return cleaned
    return value


class _Dota2Tool[ArgsT: BaseModel](Tool[ArgsT]):
    operation: Dota2Tool

    def __init__(self, client: LiquipediaClient, safety: WebSafetyPolicy) -> None:
        self._client = client
        self._safety = safety

    async def run(self, args: ArgsT, ctx: ToolContext) -> ToolResult:
        arguments = args.model_dump(mode="json", by_alias=True, exclude_none=True)
        query = arguments.get("query") or arguments.get("canonical_title")
        if isinstance(query, str) and (
            not self._safety.permits_query(query) or query != mask_secrets(query)
        ):
            raise ToolError(BLOCKED_QUERY)
        if not self._safety.permits_url(_LIQUIPEDIA):
            raise ToolError(HIDDEN_SOURCE)
        result = await self._client.call(self.operation, arguments)
        try:
            envelope = _Envelope.model_validate(result)
        except ValidationError:
            raise ToolError("Liquipedia MCP вернул данные неожиданного формата.") from None
        data = _clean(envelope.model_dump(mode="json"), self._safety)
        return ToolResult(content=json.dumps(data, ensure_ascii=False), is_error=not envelope.ok)


class SearchDota2EntitiesTool(_Dota2Tool[_SearchArgs]):
    operation = "search_dota2_entities"
    name = operation
    description = (
        "Поиск турнира или команды Dota 2 в Liquipedia по названию. "
        "Используй canonical_title и тип найденного объекта в следующем вызове. "
        "При нескольких подходящих вариантах попроси владельца выбрать."
    )
    args_model = _SearchArgs


class GetDota2TournamentTool(_Dota2Tool[_TournamentArgs]):
    operation = "get_dota2_tournament"
    name = operation
    description = (
        "Даты, формат, место, призовой фонд, участники и результаты турнира Dota 2 "
        "в Liquipedia. Для расписания используй list_dota2_matches."
    )
    args_model = _TournamentArgs


class ListDota2MatchesTool(_Dota2Tool[_MatchArgs]):
    operation = "list_dota2_matches"
    name = operation
    description = (
        "Расписание и результаты матчей конкретной команды или турнира Dota 2. "
        "По умолчанию покажи запланированные матчи. Передай status=null для всех статусов. "
        "Границы периода передавай с часовым поясом. start_time в результате указан в UTC."
    )
    args_model = _MatchArgs


def dota2_tools(client: LiquipediaClient, safety: WebSafetyPolicy) -> list[Tool[Any]]:
    return [
        SearchDota2EntitiesTool(client, safety),
        GetDota2TournamentTool(client, safety),
        ListDota2MatchesTool(client, safety),
    ]
