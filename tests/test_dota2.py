import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr

from assistant.core.contracts import Task, ToolContext, ToolError
from assistant.core.tools import ToolRegistry
from assistant.pandascore import JsonObject, PandaScoreClient, PandaScoreTool
from assistant.testing import call
from assistant.tools_builtin.dota2 import dota2_tools
from assistant.tools_builtin.web_safety import HIDDEN_ANSWER, WebSafetyPolicy


async def test_pandascore_runs_only_its_mcp_group_and_pages_in_one_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = str(tmp_path / "sportsdata-mcp")
    directory = tmp_path / "data"
    requests: list[dict[str, object]] = []
    stdout = asyncio.StreamReader()

    def write(line: bytes) -> None:
        message = json.loads(line)
        requests.append(message)
        if message["method"] == "notifications/initialized":
            return
        result: JsonObject
        if message["method"] == "initialize":
            result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}
        else:
            page = message["params"]["arguments"]["page"]
            rows = [{"id": number} for number in range(20)] if page == 1 else [{"id": 20}]
            result = {"content": [{"type": "text", "text": json.dumps(rows)}]}
        stdout.feed_data(
            (json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\n").encode()
        )

    stdin = Mock(
        write=Mock(side_effect=write), drain=AsyncMock(), close=Mock(side_effect=stdout.feed_eof)
    )
    process = Mock(returncode=None, stdin=stdin, stdout=stdout, wait=AsyncMock())
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr("assistant.core.tools.mcp_stdio.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr("assistant.pandascore.shutil.which", Mock(return_value=executable))
    monkeypatch.setenv("ASSISTANT_GITHUB_TOKEN", "test-token")
    client = PandaScoreClient(directory, SecretStr("test-panda-token"))

    rows, partial = await client.collect(
        "pandascore_matches",
        {"filter_status": "not_started"},
        limit=10,
        accept=lambda row: row["id"] == 20,
    )

    assert rows == [{"id": 20}] and not partial
    spawn.assert_awaited_once()
    assert spawn.await_args is not None
    assert spawn.await_args.args == (executable, "serve")
    env = spawn.await_args.kwargs["env"]
    assert env["PANDASCORE_TOKEN"] == "test-panda-token"
    assert env["SPORTSDATA_MCP_GROUPS"] == "pandascore"
    assert env["USERPROFILE"] == str(directory)
    assert "ASSISTANT_GITHUB_TOKEN" not in env
    assert [request["method"] for request in requests] == [
        "initialize",
        "notifications/initialized",
        "tools/call",
        "tools/call",
    ]
    assert requests[3]["params"] == {
        "name": "pandascore_matches",
        "arguments": {
            "filter_status": "not_started",
            "filter_videogame": "dota2",
            "page": 2,
            "per_page": 20,
        },
    }
    stdin.close.assert_called_once()
    process.wait.assert_awaited_once()


async def test_pandascore_does_not_expose_server_error_with_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = AsyncMock()
    session.__aenter__.return_value = session
    key = "test-panda-token"
    session.request.return_value = {"isError": True, "content": [{"text": f"HTTP 403 ({key})"}]}
    monkeypatch.setattr("assistant.pandascore.StdioMcpSession", Mock(return_value=session))
    executable = str(tmp_path / "sportsdata-mcp")
    monkeypatch.setattr("assistant.pandascore.shutil.which", Mock(return_value=executable))
    client = PandaScoreClient(tmp_path, SecretStr(key))
    with pytest.raises(ToolError, match="Проверьте токен") as error:
        await client.collect("pandascore_matches", {}, limit=1, accept=lambda _: True)
    assert key not in str(error.value)
    session.request.return_value = {"content": [], "isError": False}
    assert await client.collect("pandascore_matches", {}, limit=1, accept=lambda _: True) == (
        [],
        False,
    )


async def test_dota2_filters_and_sanitizes_pandascore_matches(tmp_path: Path) -> None:
    client = Mock(spec=PandaScoreClient)
    match: JsonObject = {
        "name": "private@example.com",
        "videogame": {"slug": "dota2"},
        "status": "not_started",
        "begin_at": "2026-12-01T04:00:00Z",
        "tournament": {"name": "Проверочный скрытый текст"},
        "serie": {"full_name": "Bangkok 2024"},
        "league": {"name": "ESL One"},
        "opponents": [{"opponent": {"id": 1, "name": "Team Spirit"}}],
        "results": [{"team_id": 1, "score": 0}],
        "untrusted": "https://example.com/wrong-source",
    }

    async def collect(
        tool: PandaScoreTool,
        filters: JsonObject,
        *,
        limit: int,
        accept: Callable[[JsonObject], bool],
    ) -> tuple[list[JsonObject], bool]:
        assert tool == "pandascore_matches" and limit == 10
        assert filters == {
            "range_begin_at": "2026-12-01T03:00:00+00:00,2026-12-02T03:00:00+00:00",
            "sort": "begin_at",
            "filter_status": "not_started",
        }
        assert accept(match)
        wrong_game: JsonObject = {**match, "videogame": {"slug": "csgo"}}
        canceled: JsonObject = {**match, "status": "canceled"}
        assert not accept(wrong_game)
        assert not accept(canceled)
        return [match], True

    client.collect = AsyncMock(side_effect=collect)
    safety = WebSafetyPolicy(hidden_terms=("скрытый текст",))
    tools = ToolRegistry(dota2_tools(client, safety))
    ctx = ToolContext(task=Task(text="Расписание Dota 2"), workdir=tmp_path)
    args = {
        "team": "Team Spirit",
        "tournament": "ESL One Bangkok 2024",
        "start": "2026-12-01T10:00:00+07:00",
        "end": "2026-12-02T10:00:00+07:00",
    }
    for filters in [
        {"start": "2026-12-01T10:00:00"},
        {"end": "2026-12-01T10:00:00+07:00"},
        {"end": "2027-01-03T10:00:00+07:00"},
        {"team": "private@example.com"},
        {"filter_videogame": "csgo"},
    ]:
        outcome = await tools.execute(call("list_dota2_matches", **(args | filters)), ctx)
        assert outcome.is_error
    client.collect.assert_not_awaited()

    outcome = await tools.execute(call("list_dota2_matches", **args), ctx)

    assert not outcome.is_error
    assert "wrong-source" not in outcome.content and "private@example.com" not in outcome.content
    assert "скрытый текст" not in outcome.content
    body = json.loads(outcome.content)
    assert body["partial"]
    assert body["matches"][0]["teams"] == [{"name": "Team Spirit", "score": None}]
    assert body["source"]["name"] == "PandaScore"
    assert safety.filter_answer("Скрытый текст", {"list_dota2_matches"}) == HIDDEN_ANSWER
