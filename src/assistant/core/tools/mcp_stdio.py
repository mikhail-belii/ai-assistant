from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

from jsonschema import Draft202012Validator, SchemaError
from pydantic import BaseModel, ConfigDict, Field, create_model

from assistant.core.contracts import RiskLevel, Tool, ToolContext, ToolError, ToolResult, ToolSpec


class _Validator(Protocol):
    def validate(self, instance: object) -> None: ...


class StdioMcpServer(BaseModel):
    """An explicitly trusted local MCP server launched as a child process."""

    model_config = ConfigDict(extra="forbid")
    name: str
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    risk: RiskLevel = RiskLevel.DANGEROUS
    timeout_s: float = Field(default=30.0, gt=0)


class McpStdioToolProvider:
    def __init__(self, servers: Sequence[StdioMcpServer]) -> None:
        names = [server.name for server in servers]
        if len(set(names)) != len(names):
            raise ValueError("MCP server names must be unique")
        self._servers = tuple(servers)

    async def list_tools(self) -> Sequence[Tool[Any]]:
        tools: list[Tool[Any]] = []
        exposed_names: set[str] = set()
        for server in self._servers:
            async with StdioMcpSession(server) as session:
                cursor: str | None = None
                seen_cursors: set[str] = set()
                while True:
                    params = {"cursor": cursor} if cursor else {}
                    result = await session.request("tools/list", params)
                    definitions = result.get("tools", [])
                    if not isinstance(definitions, list):
                        raise ToolError(
                            f"MCP server '{server.name}' returned an invalid tools list"
                        )
                    for item in cast(list[Any], definitions):
                        if not isinstance(item, dict):
                            raise ToolError(f"MCP server '{server.name}' returned an invalid tool")
                        tool = _RemoteTool(server, cast(dict[str, Any], item))
                        if tool.name in exposed_names:
                            raise ToolError(
                                f"MCP tool name collision after sanitizing: {tool.name}"
                            )
                        exposed_names.add(tool.name)
                        tools.append(tool)
                    cursor_value: object = result.get("nextCursor")
                    if cursor_value is None or cursor_value == "":
                        break
                    if not isinstance(cursor_value, str):
                        raise ToolError(f"MCP server '{server.name}' returned an invalid cursor")
                    cursor = cursor_value
                    if cursor in seen_cursors:
                        raise ToolError(f"MCP server '{server.name}' repeated a pagination cursor")
                    seen_cursors.add(cursor)
        return tools


class StdioMcpSession:
    def __init__(
        self,
        server: StdioMcpServer,
        *,
        cwd: Path | None = None,
        limit: int = 64 * 1024,
        quiet: bool = False,
    ) -> None:
        self.server = server
        self._cwd = cwd
        self._limit = limit
        self._quiet = quiet
        self.process: asyncio.subprocess.Process | None = None
        self._id = 0

    async def __aenter__(self) -> StdioMcpSession:
        try:
            self.process = await asyncio.create_subprocess_exec(
                self.server.command,
                *self.server.args,
                cwd=self._cwd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL if self._quiet else None,
                limit=self._limit,
                env={
                    key: os.environ[key]
                    for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
                    if key in os.environ
                }
                | self.server.env,
            )
            initialized = await self.request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "assistant", "version": "0.1.0"},
                },
            )
            if initialized.get("protocolVersion") != "2024-11-05":
                raise ToolError("MCP server did not negotiate protocol version 2024-11-05")
            capabilities = initialized.get("capabilities", {})
            if not isinstance(capabilities, dict) or "tools" not in capabilities:
                raise ToolError("MCP server does not advertise tools capability")
            await self.notify("notifications/initialized")
            return self
        except BaseException:
            await self._terminate()
            raise

    async def __aexit__(self, *exc: object) -> None:
        await self._terminate()

    async def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        response = await self._exchange(
            {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        )
        if "error" in response:
            error = response["error"]
            message: object = (
                cast(dict[str, Any], error).get("message", error)
                if isinstance(error, dict)
                else error
            )
            raise ToolError(f"MCP {method} failed: {message}")
        result = response.get("result", {})
        if not isinstance(result, dict):
            raise ToolError(f"MCP {method} returned an invalid result")
        return cast(dict[str, Any], result)

    async def notify(self, method: str) -> None:
        process = self._require_process()
        assert process.stdin is not None
        process.stdin.write((json.dumps({"jsonrpc": "2.0", "method": method}) + "\n").encode())
        await process.stdin.drain()

    async def _exchange(self, message: dict[str, Any]) -> dict[str, Any]:
        process = self._require_process()
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write((json.dumps(message) + "\n").encode())
        await process.stdin.drain()
        try:
            while True:
                line = await asyncio.wait_for(process.stdout.readline(), self.server.timeout_s)
                if not line:
                    raise ToolError(f"MCP server '{self.server.name}' closed its output")
                try:
                    response = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ToolError(f"MCP server '{self.server.name}' sent invalid JSON") from exc
                if isinstance(response, dict) and "method" in response and "id" not in response:
                    continue
                response_dict = cast(dict[str, Any], response)
                if response_dict.get("id") != message.get("id"):
                    raise ToolError(f"MCP server '{self.server.name}' sent an unexpected response")
                return cast(dict[str, Any], response)
        except TimeoutError as exc:
            raise ToolError(f"MCP server '{self.server.name}' timed out") from exc

    def _require_process(self) -> asyncio.subprocess.Process:
        if self.process is None or self.process.returncode is not None:
            raise ToolError(f"MCP server '{self.server.name}' is not running")
        return self.process

    async def _terminate(self) -> None:
        process = self.process
        if process is not None and process.returncode is None:
            if process.stdin is not None:
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 0.5)
            except TimeoutError:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except TimeoutError:
                    process.kill()
                    await process.wait()
        self.process = None


class _RemoteTool(Tool[Any]):
    def __init__(self, server: StdioMcpServer, definition: dict[str, Any]) -> None:
        self._server = server
        self._remote_name = str(definition["name"])
        self.name = _tool_name(server.name, self._remote_name)
        self.description = str(definition.get("description", ""))
        self.risk = server.risk
        schema = cast(
            dict[str, Any],
            definition.get("inputSchema") or {"type": "object", "properties": {}},
        )
        _reject_external_refs(schema)
        self._schema = schema
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ToolError(
                f"Invalid inputSchema for {server.name}.{self._remote_name}: {exc.message}"
            ) from exc
        self._validator = cast(_Validator, Draft202012Validator(schema))
        self.args_model = create_model(
            f"McpArgs_{server.name}_{self._remote_name}",
            __config__=ConfigDict(extra="allow"),
        )

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self._schema)

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        payload = args.model_dump(exclude_unset=True)
        try:
            self._validator.validate(payload)
        except Exception as exc:
            return ToolResult.error(f"Invalid arguments for '{self.name}': {exc}")
        async with StdioMcpSession(self._server) as session:
            result = await session.request(
                "tools/call", {"name": self._remote_name, "arguments": payload}
            )
        content = cast(list[Any], result.get("content", []))
        rendered = "\n".join(
            str(cast(dict[str, Any], item).get("text", json.dumps(item, ensure_ascii=False)))
            if isinstance(item, dict)
            else str(item)
            for item in content
        )
        if result.get("structuredContent") is not None:
            structured = json.dumps(result["structuredContent"], ensure_ascii=False)
            rendered = f"{rendered}\n{structured}" if rendered else structured
        if not rendered:
            rendered = "MCP tool completed without text output"
        return ToolResult(content=rendered, is_error=bool(result.get("isError", False)))


def _tool_name(server: str, tool: str) -> str:
    raw = f"mcp_{server}_{tool}"
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    if len(safe) > 64:
        suffix = hashlib.sha256(raw.encode()).hexdigest()[:10]
        safe = f"{safe[:53]}_{suffix}"
    return safe


def _reject_external_refs(schema: Any) -> None:
    if isinstance(schema, dict):
        values = cast(dict[str, object], schema)
        reference = values.get("$ref")
        if reference is not None and (
            not isinstance(reference, str) or not reference.startswith("#")
        ):
            raise ToolError("External JSON Schema $ref values are not supported")
        for value in values.values():
            _reject_external_refs(value)
    elif isinstance(schema, list):
        for value in cast(list[object], schema):
            _reject_external_refs(value)
