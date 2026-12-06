from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Final, Literal

import httpx
from pydantic import BaseModel, Field, JsonValue, SecretStr, StrictBool, StrictInt, ValidationError

from assistant.core.contracts import ToolError

_ENDPOINT: Final = "https://api.githubcopilot.com/mcp/"
_PROTOCOL: Final = "2025-11-25"
_MAX_RESPONSE_BYTES: Final = 2 * 1024 * 1024

type McpArguments = dict[str, JsonValue]
type McpTool = Literal[
    "actions_list",
    "create_branch",
    "create_pull_request",
    "create_repository",
    "get_commit",
    "get_file_contents",
    "get_me",
    "get_repository_tree",
    "issue_read",
    "issue_write",
    "list_issues",
    "list_pull_requests",
    "merge_pull_request",
    "pull_request_read",
    "pull_request_review_write",
    "push_files",
    "search_repositories",
]

_TOOLS: Final[tuple[McpTool, ...]] = (
    "actions_list",
    "create_branch",
    "create_pull_request",
    "create_repository",
    "get_commit",
    "get_file_contents",
    "get_me",
    "get_repository_tree",
    "issue_read",
    "issue_write",
    "list_issues",
    "list_pull_requests",
    "merge_pull_request",
    "pull_request_read",
    "pull_request_review_write",
    "push_files",
    "search_repositories",
)
_WRITES: Final = frozenset(
    {
        "create_branch",
        "create_pull_request",
        "create_repository",
        "issue_write",
        "merge_pull_request",
        "pull_request_review_write",
        "push_files",
    }
)
PULL_REVIEW_SUBMITTED: Final = "pull request review submitted successfully"
_PERMISSIONS: Final[dict[McpTool, str]] = {
    "actions_list": "Actions — Read",
    "create_branch": "Contents — Read and write",
    "create_pull_request": "Pull requests — Read and write",
    "create_repository": "Repository creation — Read and write или Administration — Read and write",
    "get_commit": "Contents — Read",
    "get_file_contents": "Contents — Read",
    "get_repository_tree": "Contents — Read",
    "issue_read": "Issues — Read",
    "issue_write": "Issues — Read and write",
    "list_issues": "Issues — Read",
    "list_pull_requests": "Pull requests — Read",
    "merge_pull_request": "Contents — Read and write",
    "pull_request_read": "Pull requests — Read",
    "pull_request_review_write": "Pull requests — Read and write",
    "push_files": "Contents — Read and write, для CI также Workflows — Read and write",
    "search_repositories": "Metadata — Read",
}


class GitHubMcpError(ToolError):
    pass


class GitHubMcpNotFound(GitHubMcpError):
    pass


class GitHubMcpUncertainWrite(GitHubMcpError):
    pass


class _Reply(BaseModel):
    jsonrpc: str
    id: StrictInt
    result: McpArguments | None = None
    error: McpArguments | None = None


class _ToolResult(BaseModel):
    isError: StrictBool = False
    structuredContent: JsonValue = None
    content: list[McpArguments] = Field(default_factory=list[McpArguments])


class GitHubMcpSession:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._request_id = 0

    async def initialize(self) -> None:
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
            or server.get("name") != "github-mcp-server"
        ):
            raise GitHubMcpError("GitHub MCP вернул неподдерживаемый протокол или имя сервера.")
        self._client.headers["MCP-Protocol-Version"] = _PROTOCOL
        async with self._client.stream(
            "POST", _ENDPOINT, json={"jsonrpc": "2.0", "method": "notifications/initialized"}
        ) as response:
            if response.status_code != 202:
                raise GitHubMcpError("GitHub MCP не подтвердил подключение.")

    async def _request(self, method: str, params: McpArguments) -> McpArguments:
        self._request_id += 1
        message = {"jsonrpc": "2.0", "id": self._request_id, "method": method, "params": params}
        async with self._client.stream("POST", _ENDPOINT, json=message) as response:
            if response.is_redirect:
                raise GitHubMcpError("GitHub MCP перенаправил запрос.")
            if response.status_code in {401, 403}:
                raise GitHubMcpError("GitHub MCP отклонил токен или разрешения.")
            if response.status_code == 429:
                raise GitHubMcpError("GitHub MCP ограничил частоту запросов. Повторите позже.")
            if not response.is_success:
                raise GitHubMcpError("GitHub MCP не выполнил запрос.")
            if method == "initialize" and (session_id := response.headers.get("Mcp-Session-Id")):
                self._client.headers["Mcp-Session-Id"] = session_id
            async for data in _response_messages(response):
                reply = _Reply.model_validate_json(data)
                if (
                    reply.jsonrpc != "2.0"
                    or reply.id != self._request_id
                    or reply.error is not None
                    or reply.result is None
                ):
                    raise GitHubMcpError("GitHub MCP вернул неожиданный ответ.")
                return reply.result
        raise GitHubMcpError("GitHub MCP завершил ответ без результата.")

    async def _tool_result(self, name: McpTool, arguments: McpArguments) -> _ToolResult:
        try:
            async with asyncio.timeout(25):
                result = _ToolResult.model_validate(
                    await self._request("tools/call", {"name": name, "arguments": arguments})
                )
        except (TimeoutError, httpx.RequestError, GitHubMcpError, ValidationError):
            if name in _WRITES:
                raise GitHubMcpUncertainWrite(
                    "GitHub MCP не подтвердил результат записи. Проверьте GitHub перед повтором."
                ) from None
            raise GitHubMcpError("Не удалось получить ответ от GitHub MCP.") from None
        if result.isError:
            message = " ".join(
                item_text
                for item in result.content
                if isinstance(item_text := item.get("text"), str)
            ).casefold()
            if "resource not accessible" in message or "insufficient permission" in message:
                permission = _PERMISSIONS.get(name)
                detail = f" Для этой операции проверьте {permission}." if permission else ""
                raise GitHubMcpError(f"GitHub MCP отклонил доступ токену.{detail}")
            if name == "get_commit" and "no commit found for sha" in message:
                raise GitHubMcpNotFound("GitHub MCP не нашёл ветку или коммит.")
            if name == "merge_pull_request" and any(
                marker in message
                for marker in (
                    "required status check",
                    "required review",
                    "protected branch",
                    "repository rule",
                    "merge queue",
                    "base branch policy",
                    "merge is blocked",
                    "pull request is not mergeable",
                )
            ):
                raise GitHubMcpError(
                    "GitHub заблокировал слияние. Проверьте конфликты, обязательные ревью, "
                    "проверки и правила целевой ветки."
                )
            if name in _WRITES:
                raise GitHubMcpUncertainWrite(
                    "GitHub MCP не подтвердил операцию записи. Проверьте GitHub перед повтором."
                )
            raise GitHubMcpError("GitHub MCP отклонил запрос. Проверьте доступ и параметры.")
        return result

    async def call(self, name: McpTool, arguments: McpArguments) -> JsonValue:
        result = await self._tool_result(name, arguments)
        if result.structuredContent is not None:
            return result.structuredContent
        if len(result.content) == 1 and result.content[0].get("type") == "text":
            content = result.content[0].get("text")
            if isinstance(content, str):
                try:
                    value: JsonValue = json.loads(content)
                    return value
                except ValueError:
                    if name == "pull_request_review_write" and content == PULL_REVIEW_SUBMITTED:
                        return {"message": content}
        if name in _WRITES:
            raise GitHubMcpUncertainWrite(
                "GitHub MCP вернул неполное подтверждение записи. Проверьте GitHub перед повтором."
            )
        raise GitHubMcpError("GitHub MCP не вернул данные ожидаемого формата.")

    async def read_file(self, arguments: McpArguments, expected_sha: str) -> str:
        result = await self._tool_result("get_file_contents", arguments)
        resources = [
            item.get("resource") for item in result.content if item.get("type") == "resource"
        ]
        if len(resources) == 1 and isinstance(resources[0], dict):
            text = resources[0].get("text")
            if isinstance(text, str):
                return text
        if (
            len(result.content) == 1
            and result.content[0].get("type") == "text"
            and result.content[0].get("text")
            == f"successfully downloaded empty file (SHA: {expected_sha})"
        ):
            return ""
        raise GitHubMcpError("GitHub MCP не вернул текст файла.")

    async def close(self) -> None:
        if "Mcp-Session-Id" in self._client.headers:
            try:
                async with asyncio.timeout(2):
                    async with self._client.stream("DELETE", _ENDPOINT):
                        pass
            except (TimeoutError, httpx.RequestError):
                pass


async def _response_messages(response: httpx.Response) -> AsyncIterator[bytes]:
    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type not in {"application/json", "text/event-stream"}:
        raise GitHubMcpError("GitHub MCP вернул неподдерживаемый формат ответа.")
    buffer = bytearray()
    event_data: list[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > _MAX_RESPONSE_BYTES:
            raise GitHubMcpError("Ответ GitHub MCP превысил допустимый размер.")
        buffer.extend(chunk)
        if content_type == "application/json":
            continue
        while (line_end := buffer.find(b"\n")) >= 0:
            line = bytes(buffer[:line_end]).removesuffix(b"\r")
            del buffer[: line_end + 1]
            if line.startswith(b"data:"):
                event_data.append(line[5:].removeprefix(b" "))
            elif not line and event_data:
                yield b"\n".join(event_data)
                event_data.clear()
    if content_type == "application/json":
        yield bytes(buffer)


class GitHubMcpClient:
    def __init__(self, token: SecretStr, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._token = token
        self._transport = transport

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[GitHubMcpSession]:
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=15,
            follow_redirects=False,
            trust_env=False,
            headers={
                "Authorization": f"Bearer {self._token.get_secret_value()}",
                "Accept": "application/json, text/event-stream",
                "X-MCP-Tools": ",".join(_TOOLS),
            },
        ) as client:
            session = GitHubMcpSession(client)
            try:
                async with asyncio.timeout(20):
                    await session.initialize()
                yield session
            except (TimeoutError, httpx.RequestError, ValidationError):
                raise GitHubMcpError("Не удалось подключиться к GitHub MCP.") from None
            finally:
                await session.close()
