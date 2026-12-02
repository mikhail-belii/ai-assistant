import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from assistant.core.contracts import Task, ToolContext
from assistant.core.tools import ToolRegistry
from assistant.liquipedia import LiquipediaClient
from assistant.testing import call
from assistant.tools_builtin.dota2 import dota2_tools
from assistant.tools_builtin.web_safety import HIDDEN_ANSWER, WebSafetyPolicy


async def test_liquipedia_stdio_reuses_handshake_and_limits_child_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entrypoint = tmp_path / "node_modules/liquipedia-dota2-mcp/dist/cli.js"
    entrypoint.parent.mkdir(parents=True)
    entrypoint.touch()
    requests: list[dict[str, object]] = []
    stdout = asyncio.StreamReader()

    def write(line: bytes) -> None:
        message = json.loads(line)
        requests.append(message)
        if message["method"] == "notifications/initialized":
            return
        result: dict[str, object]
        if message["method"] == "initialize":
            result = {
                "serverInfo": {"name": "liquipedia-dota2-mcp", "version": "0.1.0"},
                "protocolVersion": "2025-11-25",
            }
        else:
            result = {"structuredContent": {"ok": True}, "content": []}
        stdout.feed_data(
            (json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\n").encode()
        )

    stdin = Mock(
        write=Mock(side_effect=write), drain=AsyncMock(), close=Mock(side_effect=stdout.feed_eof)
    )
    process = Mock(returncode=None, stdin=stdin, stdout=stdout, wait=AsyncMock())
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr("assistant.liquipedia.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr("assistant.liquipedia.shutil.which", Mock(return_value="node"))
    monkeypatch.setenv("ASSISTANT_GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("NODE_OPTIONS", "test-option")
    client = LiquipediaClient(tmp_path, "AssistantTest/0.1 (https://example.com/)")

    assert await client.call("search_dota2_entities", {"query": "ESL"}) == {"ok": True}
    await client.call("get_dota2_tournament", {"canonical_title": "ESL One"})
    await client.close()

    spawn.assert_awaited_once()
    assert spawn.await_args is not None
    assert spawn.await_args.args == ("node", str(entrypoint))
    env = spawn.await_args.kwargs["env"]
    assert "NODE_OPTIONS" not in env and "ASSISTANT_GITHUB_TOKEN" not in env
    assert env["LIQUIPEDIA_CACHE_PATH"] == str(tmp_path / "cache.sqlite")
    assert [request["method"] for request in requests] == [
        "initialize",
        "notifications/initialized",
        "tools/call",
        "tools/call",
    ]
    assert requests[3]["params"] == {
        "name": "get_dota2_tournament",
        "arguments": {"canonical_title": "ESL One"},
    }
    stdin.close.assert_called_once()
    process.wait.assert_awaited_once()


async def test_dota2_rejects_bad_inputs_and_sanitizes_structured_results(tmp_path: Path) -> None:
    client = Mock(spec=LiquipediaClient)
    client.call = AsyncMock(
        return_value={
            "ok": True,
            "data": {"matches": [], "text": "Персональные данные private@example.com"},
            "coverage": {"matches": "unavailable"},
            "source": {"page_url": "https://example.com/wrong-source", "is_stale": True},
            "warnings": ["Проверочный скрытый текст"],
            "error": None,
        }
    )
    safety = WebSafetyPolicy(hidden_terms=("скрытый текст",))
    tools = ToolRegistry(dota2_tools(client, safety))
    ctx = ToolContext(task=Task(text="Расписание Dota 2"), workdir=tmp_path)
    args = {"scope_type": "team", "canonical_title": "Team Spirit"}

    for filters in [
        {"from": "2026-12-01T10:00:00"},
        {"from": "2026-12-02T10:00:00Z", "to": "2026-12-01T10:00:00Z"},
        {"canonical_title": "private@example.com"},
        {"unknown": "value"},
    ]:
        outcome = await tools.execute(call("list_dota2_matches", **(args | filters)), ctx)
        assert outcome.is_error
    client.call.assert_not_awaited()

    outcome = await tools.execute(call("list_dota2_matches", **args), ctx)
    assert not outcome.is_error
    assert "wrong-source" not in outcome.content and "private@example.com" not in outcome.content
    assert "скрытый текст" not in outcome.content
    body = json.loads(outcome.content)
    assert body["coverage"]["matches"] == "unavailable" and body["source"]["is_stale"]
    client.call.assert_awaited_once_with(
        "list_dota2_matches", {**args, "limit": 10, "status": "scheduled"}
    )
    assert safety.filter_answer("Скрытый текст", {"list_dota2_matches"}) == HIDDEN_ANSWER
