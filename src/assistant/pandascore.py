from __future__ import annotations

import asyncio
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal

from pydantic import JsonValue, SecretStr, TypeAdapter, ValidationError

from assistant.core.contracts import ToolError
from assistant.core.tools.mcp_stdio import StdioMcpServer, StdioMcpSession

type JsonObject = dict[str, JsonValue]
type PandaScoreTool = Literal["pandascore_matches", "pandascore_tournaments"]

DOTA2_TOOLS: Final = frozenset({"list_dota2_matches", "list_dota2_tournaments"})
_PACKAGE: Final = "sportsdata-mcp"
_PAGE_SIZE: Final = 20
_MAX_PAGES: Final = 4
_MCP_LIMIT: Final = 1024 * 1024
_ROWS = TypeAdapter(list[JsonObject])
_ERROR_STATUS = re.compile(r"\b(401|403|429)\b")


class PandaScoreClient:
    """Fetch bounded pages through the PandaScore tools of sportsdata-mcp."""

    def __init__(self, directory: Path, token: SecretStr) -> None:
        self._directory = directory
        self._token = token

    async def collect(
        self,
        tool: PandaScoreTool,
        filters: JsonObject,
        *,
        limit: int,
        accept: Callable[[JsonObject], bool],
    ) -> tuple[list[JsonObject], bool]:
        token = self._token.get_secret_value().strip()
        if not token or not token.isascii() or not token.isprintable() or " " in token:
            raise ToolError("Укажите токен в ASSISTANT_PANDASCORE_TOKEN.")
        executable = shutil.which(_PACKAGE)
        if executable is None or not Path(executable).is_absolute():
            raise ToolError("Установите sportsdata-mcp по инструкции в README и проверьте PATH.")
        server = StdioMcpServer(
            name="pandascore",
            command=executable,
            args=["serve"],
            env={
                "PANDASCORE_TOKEN": token,
                "SPORTSDATA_MCP_GROUPS": "pandascore",
                "SPORTSDATA_MCP_MAX_BYTES": str(_MCP_LIMIT // 4),
                "HOME": str(self._directory),
                "USERPROFILE": str(self._directory),
            },
        )
        selected: list[JsonObject] = []
        seen: set[int] = set()
        session = StdioMcpSession(server, cwd=self._directory, limit=_MCP_LIMIT, quiet=True)
        try:
            self._directory.mkdir(parents=True, exist_ok=True)
            async with asyncio.timeout(90), session:
                for page in range(1, _MAX_PAGES + 1):
                    result = await session.request(
                        "tools/call",
                        {
                            "name": tool,
                            "arguments": {
                                **filters,
                                "filter_videogame": "dota2",
                                "page": page,
                                "per_page": _PAGE_SIZE,
                            },
                        },
                    )
                    rows = _read_rows(result)
                    for row in rows:
                        row_id = row.get("id")
                        if isinstance(row_id, int):
                            if row_id in seen:
                                continue
                            seen.add(row_id)
                        if accept(row):
                            selected.append(row)
                    if len(selected) >= limit or len(rows) < _PAGE_SIZE:
                        return selected[:limit], len(selected) > limit or len(rows) == _PAGE_SIZE
        except TimeoutError:
            raise ToolError("PandaScore MCP не ответил вовремя. Повторите запрос позже.") from None
        except (OSError, ValueError, ToolError) as exc:
            raise ToolError(_error_message(str(exc))) from None
        return selected, True


def _read_rows(result: JsonObject) -> list[JsonObject]:
    content = result.get("content")
    messages = (
        [
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        if isinstance(content, list)
        else []
    )
    if result.get("isError") is True:
        raise ToolError(" ".join(str(message) for message in messages))
    payload = result.get("structuredContent")
    if isinstance(payload, dict) and "result" in payload:
        payload = payload["result"]
    if isinstance(payload, list):
        return _ROWS.validate_python(payload)
    if payload is None and content == []:
        return []
    if len(messages) == 1 and isinstance(messages[0], str):
        try:
            return _ROWS.validate_json(messages[0])
        except ValidationError:
            pass
    raise ToolError("PandaScore MCP вернул данные неожиданного формата.")


def _error_message(message: str) -> str:
    match = _ERROR_STATUS.search(message)
    if match is not None:
        if match[1] == "429":
            return "PandaScore ограничил частоту запросов. Повторите позже."
        return "PandaScore отклонил запрос. Проверьте токен и доступ на вашем тарифе."
    return "Не удалось получить данные через PandaScore MCP. Проверьте установку и подключение."
