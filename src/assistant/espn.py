from __future__ import annotations

import asyncio
import re
import shutil
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Final, Literal

from pydantic import JsonValue, TypeAdapter, ValidationError

from assistant.core.contracts import ToolError
from assistant.core.tools.mcp_stdio import StdioMcpServer, StdioMcpSession

type JsonObject = dict[str, JsonValue]
type EspnTool = Literal["espn_scoreboard", "espn_standings"]

SPORTS_TOOLS: Final = frozenset({"list_sports_events", "get_sports_standings"})
_PACKAGE: Final = "sportsdata-mcp"
_MCP_LIMIT: Final = 2 * 1024 * 1024
_PAYLOAD = TypeAdapter(JsonObject)


class EspnClient:
    """Call only the scoreboard and standings tools of the local ESPN MCP group."""

    def __init__(self, directory: Path, executable: Path | None = None) -> None:
        self._directory = directory
        self._executable = executable

    async def fetch(self, tool: EspnTool, arguments: JsonObject) -> JsonObject:
        async with self._session() as session:
            return await self._call(session, tool, arguments)

    async def scoreboards(
        self, sport: str, league: str, dates: Iterable[date]
    ) -> tuple[list[JsonObject], bool]:
        boards: list[JsonObject] = []
        try:
            async with self._session() as session:
                for day in dates:
                    board = await self._call(
                        session,
                        "espn_scoreboard",
                        {"sport": sport, "league": league, "dates": day.strftime("%Y%m%d")},
                    )
                    if not isinstance(board.get("events"), list):
                        raise ToolError("ESPN не вернул расписание для этой лиги или даты.")
                    boards.append(board)
        except ToolError:
            if not boards:
                raise
            return boards, True
        return boards, False

    @asynccontextmanager
    async def _session(self) -> AsyncGenerator[StdioMcpSession]:
        executable = str(self._executable) if self._executable else shutil.which(_PACKAGE)
        if not executable or not Path(executable).is_absolute():
            raise ToolError(
                "Установите sportsdata-mcp и добавьте его в PATH "
                "или задайте абсолютный путь в ASSISTANT_ESPN_MCP_EXECUTABLE."
            )
        server = StdioMcpServer(
            name="espn",
            command=executable,
            args=["serve"],
            env={
                "SPORTSDATA_MCP_GROUPS": "espn.scores",
                "SPORTSDATA_MCP_MAX_BYTES": str(_MCP_LIMIT // 4),
                "HOME": str(self._directory),
                "USERPROFILE": str(self._directory),
            },
        )
        session = StdioMcpSession(server, cwd=self._directory, limit=_MCP_LIMIT, quiet=True)
        try:
            self._directory.mkdir(parents=True, exist_ok=True)
            async with asyncio.timeout(25), session:
                yield session
        except TimeoutError:
            raise ToolError("ESPN MCP не ответил вовремя. Повторите запрос позже.") from None
        except (OSError, ValueError, ToolError) as exc:
            if re.search(r"\b429\b", str(exc)):
                raise ToolError("ESPN ограничил частоту запросов. Повторите позже.") from None
            if "timed out" in str(exc):
                raise ToolError("ESPN MCP не ответил вовремя. Повторите запрос позже.") from None
            raise ToolError(
                "Не удалось получить данные через ESPN MCP. Проверьте подключение, "
                "лигу и период запроса."
            ) from None

    @staticmethod
    async def _call(session: StdioMcpSession, tool: EspnTool, arguments: JsonObject) -> JsonObject:
        reply = await session.request("tools/call", {"name": tool, "arguments": arguments})
        return _read_payload(_PAYLOAD.validate_python(reply))


def _read_payload(reply: JsonObject) -> JsonObject:
    content = reply.get("content")
    messages = (
        []
        if not isinstance(content, list)
        else [
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
    )
    if reply.get("isError") is True:
        raise ToolError(" ".join(str(message) for message in messages))
    payload = reply.get("structuredContent")
    if isinstance(payload, dict):
        body = _PAYLOAD.validate_python(payload)
        if isinstance(body.get("result"), dict):
            return _PAYLOAD.validate_python(body["result"])
        if body:
            return body
    if len(messages) == 1 and isinstance(messages[0], str):
        try:
            return _PAYLOAD.validate_json(messages[0])
        except ValidationError:
            pass
    raise ToolError("ESPN MCP вернул данные неожиданного формата.")
