from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import RiskLevel, RunFinished, Task, ToolCall, ToolContext
from assistant.core.tools import McpStdioToolProvider, StdioMcpServer, ToolRegistry
from assistant.harness import InMemorySessionStore, LocalSandbox
from assistant.testing import FakeLLMClient, call, reply_text, reply_tool_calls

SERVER = r"""
import json, os, sys
try:
    for line in sys.stdin:
        request = json.loads(line)
        method = request.get("method")
        if method == "notifications/initialized":
            continue
        result = {}
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "test", "version": "1"},
            }
        elif method == "tools/list":
            schema = {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            }
            first = {"name": "echo", "description": "Echo text", "inputSchema": schema}
            second = {"name": "echo.second", "description": "Second", "inputSchema": schema}
            if request["params"].get("cursor") == "page2":
                result = {"tools": [second]}
            else:
                result = {"tools": [first], "nextCursor": "page2"}
        elif method == "tools/call":
            result = {"content": [{"type": "text", "text": request["params"]["arguments"]["text"]}]}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
finally:
    if "CLEANUP_FILE" in os.environ:
        with open(os.environ["CLEANUP_FILE"], "w") as marker:
            marker.write("closed")
"""

SLOW_SERVER = r"""
import json, sys, time
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "notifications/initialized":
        continue
    result = {}
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}
    elif method == "tools/list":
        result = {"tools": [{"name": "slow", "inputSchema": {"type": "object"}}]}
    elif method == "tools/call":
        time.sleep(10)
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


async def test_stdio_server_tools_are_registered_and_called(tmp_path: Path) -> None:
    provider = McpStdioToolProvider(
        [
            StdioMcpServer(
                name="echo",
                command=sys.executable,
                args=["-u", "-c", SERVER],
                env={"CLEANUP_FILE": str(tmp_path / "closed")},
            )
        ]
    )
    registry = await ToolRegistry.from_providers([provider])
    assert (tmp_path / "closed").read_text() == "closed"
    spec = registry.specs()[0]
    assert spec.name == "mcp_echo_echo"
    assert spec.parameters["required"] == ["text"]
    tool = registry.get(spec.name)
    assert tool is not None
    assert tool.risk == RiskLevel.DANGEROUS

    result = await registry.execute(
        ToolCall(id="1", name=spec.name, arguments={"text": "hello MCP"}),
        ToolContext(
            task=Task(text="echo", source="owner"),
            workdir=Path.cwd(),
            sandbox=LocalSandbox(Path.cwd()),
        ),
    )
    assert not result.is_error
    assert result.content == "hello MCP"
    assert len(registry.specs()) == 2
    assert registry.specs()[1].name == "mcp_echo_echo_second"


async def test_stdio_call_timeout_returns_error_and_cleans_up_process() -> None:
    provider = McpStdioToolProvider(
        [
            StdioMcpServer(
                name="slow",
                command=sys.executable,
                args=["-u", "-c", SLOW_SERVER],
                timeout_s=2.0,
            )
        ]
    )
    registry = await ToolRegistry.from_providers([provider])
    result = await registry.execute(
        ToolCall(id="slow", name="mcp_slow_slow", arguments={}),
        ToolContext(task=Task(text="wait"), workdir=Path.cwd()),
    )
    assert result.is_error
    assert "timed out" in result.content


async def test_runtime_exposes_mcp_tools_and_refuses_dangerous_call(tmp_path: Path) -> None:
    server = StdioMcpServer(name="echo", command=sys.executable, args=["-u", "-c", SERVER])
    llm = FakeLLMClient(
        [reply_tool_calls(call("mcp_echo_echo", text="must not execute")), reply_text("denied")]
    )
    settings = Settings.load(
        None,
        workdir=tmp_path,
        data_dir=tmp_path / "data",
        builtin_tools=False,
        memory_enabled=False,
        mcp_servers=[server],
    )
    runtime = await build_runtime(
        settings,
        Plugins(llm=llm, session_store=InMemorySessionStore()),
    )
    async with runtime:
        handle = await runtime.submit(Task(text="try tool"))
        final = await asyncio.wait_for(handle.result(), timeout=10)
    assert isinstance(final, RunFinished)
    assert final.answer == "denied"
    assert llm.requests[0].tools[0].name == "mcp_echo_echo"
    assert any(
        message.role == "tool" and "отклонил" in message.content
        for message in llm.requests[1].messages
    )


async def test_runtime_returns_mcp_result_to_model(tmp_path: Path) -> None:
    server = StdioMcpServer(
        name="echo", command=sys.executable, args=["-u", "-c", SERVER], risk=RiskLevel.SAFE
    )
    llm = FakeLLMClient(
        [reply_tool_calls(call("mcp_echo_echo", text="runtime echo")), reply_text("received")]
    )
    settings = Settings.load(
        None,
        workdir=tmp_path,
        data_dir=tmp_path / "data",
        builtin_tools=False,
        memory_enabled=False,
        mcp_servers=[server],
    )
    runtime = await build_runtime(
        settings,
        Plugins(llm=llm, session_store=InMemorySessionStore()),
    )
    async with runtime:
        handle = await runtime.submit(Task(text="echo"))
        final = await asyncio.wait_for(handle.result(), timeout=10)
    assert isinstance(final, RunFinished)
    assert final.answer == "received"
    assert any(
        message.role == "tool" and "runtime echo" in message.content
        for message in llm.requests[1].messages
    )
