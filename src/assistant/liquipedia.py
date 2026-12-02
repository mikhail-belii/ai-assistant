from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from contextlib import suppress
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, JsonValue, StrictInt, ValidationError

from assistant.core.contracts import ToolError

type Dota2Tool = Literal["search_dota2_entities", "get_dota2_tournament", "list_dota2_matches"]
type JsonObject = dict[str, JsonValue]

DOTA2_TOOLS: Final = frozenset(
    {"search_dota2_entities", "get_dota2_tournament", "list_dota2_matches"}
)
_PACKAGE: Final = "liquipedia-dota2-mcp"
_VERSION: Final = "0.1.0"
_PROTOCOL: Final = "2025-11-25"
_USER_AGENT = re.compile(
    r"[^/\s]+/\d+\.\d+(?:\.\d+)? +\((?:https?://[^)\s]+|(?:mailto:)?[^)\s]+@[^)\s]+)\)",
    re.IGNORECASE | re.ASCII,
)
_PROCESS_ENV = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR"}


class _Reply(BaseModel):
    jsonrpc: Literal["2.0"]
    id: StrictInt | None = None
    result: JsonObject | None = None
    error: JsonObject | None = None
    method: str | None = None


class LiquipediaClient:
    """A stdio client for the three read operations of the pinned Dota 2 package."""

    def __init__(self, directory: Path, user_agent: str) -> None:
        self._directory = directory
        self._user_agent = user_agent.strip()
        self._lock = asyncio.Lock()
        self._process: asyncio.subprocess.Process | None = None
        self._request_id = 0

    async def call(self, name: Dota2Tool, arguments: JsonObject) -> JsonObject:
        if name not in DOTA2_TOOLS:
            raise ToolError("Этот инструмент Liquipedia не подключён.")
        async with self._lock:
            try:
                # The upstream cache and request queue live in the subprocess.
                async with asyncio.timeout(110):
                    if self._process is None or self._process.returncode is not None:
                        await self._disconnect()
                        await self._connect()
                    result = await self._request(
                        "tools/call", {"name": name, "arguments": arguments}
                    )
                    body = result.get("structuredContent")
                    if not isinstance(body, dict):
                        raise ToolError("Liquipedia MCP не вернул структурированные данные.")
                    return body
            except asyncio.CancelledError:
                await self._disconnect()
                raise
            except TimeoutError:
                await self._disconnect()
                raise ToolError(
                    "Liquipedia MCP не ответил вовремя. Повторите запрос позже."
                ) from None
            except (OSError, ValueError):
                await self._disconnect()
                raise ToolError("Не удалось обменяться данными с Liquipedia MCP.") from None
            except ToolError:
                await self._disconnect()
                raise

    async def close(self) -> None:
        async with self._lock:
            await self._disconnect()

    async def _connect(self) -> None:
        if (
            len(self._user_agent) > 250
            or not self._user_agent.isascii()
            or not self._user_agent.isprintable()
            or not _USER_AGENT.fullmatch(self._user_agent)
        ):
            raise ToolError("Укажите контактный User-Agent в ASSISTANT_DOTA2_USER_AGENT.")
        entrypoint = self._directory / "node_modules" / _PACKAGE / "dist" / "cli.js"
        node = shutil.which("node")
        if node is None or not entrypoint.is_file():
            raise ToolError("Установите Node.js 22+ и liquipedia-dota2-mcp по инструкции в README.")
        env = {key: value for key, value in os.environ.items() if key.upper() in _PROCESS_ENV}
        env.update(
            LIQUIPEDIA_USER_AGENT=self._user_agent,
            LIQUIPEDIA_CACHE_PATH=str(self._directory / "cache.sqlite"),
        )
        self._process = await asyncio.create_subprocess_exec(
            node,
            str(entrypoint),
            cwd=self._directory,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=1024 * 1024,
        )
        result = await self._request(
            "initialize",
            {
                "protocolVersion": _PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "Assistant", "version": "0.1.0"},
            },
        )
        server = result.get("serverInfo")
        if (
            result.get("protocolVersion") != _PROTOCOL
            or not isinstance(server, dict)
            or server.get("name") != _PACKAGE
            or server.get("version") != _VERSION
        ):
            raise ToolError("Установленная версия Liquipedia MCP несовместима с ассистентом.")
        await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    async def _send(self, message: JsonObject) -> None:
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(json.dumps(message).encode("utf-8") + b"\n")
        await self._process.stdin.drain()

    async def _request(self, method: str, params: JsonObject) -> JsonObject:
        assert self._process is not None and self._process.stdout is not None
        self._request_id += 1
        request_id = self._request_id
        await self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        for _ in range(16):
            line = await self._process.stdout.readline()
            if not line:
                raise ToolError("Процесс Liquipedia MCP завершился. Проверьте Node.js и установку.")
            try:
                reply = _Reply.model_validate_json(line)
            except ValidationError:
                raise ToolError("Liquipedia MCP вернул ответ неожиданного формата.") from None
            if reply.id is None and reply.method is not None:
                continue
            if (
                reply.id != request_id
                or reply.method is not None
                or reply.result is None
                or reply.error is not None
            ):
                raise ToolError("Liquipedia MCP отклонил запрос или вернул неожиданный ответ.")
            return reply.result
        raise ToolError("Liquipedia MCP не подтвердил запрос.")

    async def _disconnect(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.stdin is not None:
            process.stdin.close()
        try:
            async with asyncio.timeout(1):
                await _wait_for_exit(process)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await _wait_for_exit(process)


async def _wait_for_exit(process: asyncio.subprocess.Process) -> None:
    if process.stdout is not None:
        while await process.stdout.read(64 * 1024):
            pass
    await process.wait()
