import asyncio
import json
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from zoneinfo import ZoneInfo

import pytest

from assistant.core.contracts import Task, ToolContext, ToolError
from assistant.core.tools import ToolRegistry
from assistant.espn import EspnClient, JsonObject
from assistant.testing import call
from assistant.tools_builtin.sports import sports_tools
from assistant.tools_builtin.web_safety import HIDDEN_ANSWER, WebSafetyPolicy


async def test_espn_uses_local_stdio_with_only_scores_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "sportsdata-mcp"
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
            result = {"content": [{"type": "text", "text": '{"events":[]}'}]}
        stdout.feed_data(
            (json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\n").encode()
        )

    stdin = Mock(
        write=Mock(side_effect=write), drain=AsyncMock(), close=Mock(side_effect=stdout.feed_eof)
    )
    process = Mock(returncode=None, stdin=stdin, stdout=stdout, wait=AsyncMock())
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr("assistant.core.tools.mcp_stdio.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setenv("ASSISTANT_GITHUB_TOKEN", "test-token")

    client = EspnClient(directory, executable)
    days = [date(2026, 12, 12), date(2026, 12, 13)]
    assert await client.scoreboards("soccer", "eng.1", days) == ([{"events": []}] * 2, False)
    assert spawn.await_args is not None
    assert spawn.await_args.args == (str(executable), "serve")
    env = spawn.await_args.kwargs["env"]
    assert env["SPORTSDATA_MCP_GROUPS"] == "espn.scores"
    assert env["USERPROFILE"] == str(directory)
    assert "ASSISTANT_GITHUB_TOKEN" not in env
    assert [request["method"] for request in requests] == [
        "initialize",
        "notifications/initialized",
        "tools/call",
        "tools/call",
    ]
    for request, day in zip(requests[2:], days, strict=True):
        assert request["params"] == {
            "name": "espn_scoreboard",
            "arguments": {"sport": "soccer", "league": "eng.1", "dates": f"{day:%Y%m%d}"},
        }
    stdin.close.assert_called_once()
    process.wait.assert_awaited_once()


async def test_espn_redacts_upstream_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.request.return_value = {"isError": True, "content": [{"text": "429 private details"}]}
    monkeypatch.setattr("assistant.espn.StdioMcpSession", Mock(return_value=session))
    client = EspnClient(tmp_path, tmp_path / "sportsdata-mcp")
    with pytest.raises(ToolError, match="ограничил частоту") as error:
        await client.fetch("espn_scoreboard", {})
    assert "private details" not in str(error.value)
    session.request.side_effect = [
        {"structuredContent": {"events": []}},
        {"isError": True, "content": [{"text": "HTTP 503"}]},
    ]
    boards, partial = await client.scoreboards(
        "soccer", "eng.1", [date(2026, 12, 12), date(2026, 12, 13)]
    )
    assert boards == [{"events": []}] and partial


def _match(name: str, day: int, state: str, status: str) -> JsonObject:
    return {
        "name": name,
        "date": f"2026-12-{day:02d}T12:00Z",
        "links": [{"href": "https://www.espn.com/soccer/match/_/gameId/12?token=omit"}],
        "competitions": [
            {
                "status": {"type": {"state": state, "name": status}},
                "competitors": [
                    {"team": {"displayName": "Arsenal", "abbreviation": "ARS"}, "score": "0"},
                    {"team": {"displayName": "Everton"}, "score": "0"},
                ],
                "odds": [{"details": "sports betting"}],
            }
        ],
    }


async def test_espn_schedule_filters_and_cleans_results(tmp_path: Path) -> None:
    client = Mock(spec=EspnClient)
    client.scoreboards = AsyncMock(
        return_value=(
            [
                {
                    "events": [
                        _match("Private person@example.com", 12, "pre", "STATUS_SCHEDULED"),
                        _match("Earlier kickoff", 11, "pre", "STATUS_SCHEDULED"),
                        _match("Cancelled kickoff", 11, "pre", "STATUS_CANCELED"),
                        _match("Final", 10, "post", "STATUS_FINAL"),
                        _match("Outside local date range", 13, "pre", "STATUS_SCHEDULED"),
                    ],
                }
            ],
            False,
        )
    )
    safety = WebSafetyPolicy(hidden_terms=("Скрытый текст",))
    registry = ToolRegistry(sports_tools(client, safety, ZoneInfo("Asia/Tomsk")))
    ctx = ToolContext(task=Task(text="Расписание"), workdir=tmp_path)
    args = {
        "sport": "soccer",
        "league": "eng.1",
        "start_date": "2026-12-10",
        "end_date": "2026-12-12",
    }

    for rejected in (
        {"league": "../bad"},
        {"team": "person@example.com"},
        {"end_date": "2027-01-01"},
    ):
        error = await registry.execute(call("list_sports_events", **(args | rejected)), ctx)
        assert error.is_error
    client.scoreboards.assert_not_awaited()

    result = await registry.execute(call("list_sports_events", **args, team="ARS", limit=1), ctx)
    client.scoreboards.assert_awaited_once_with(
        "soccer", "eng.1", [date(2026, 12, day) for day in range(9, 14)]
    )
    assert not result.is_error
    body = json.loads(result.content)
    assert body["partial"] is True
    assert [event["name"] for event in body["events"]] == ["Earlier kickoff"]
    assert body["events"][0]["participants"][0]["score"] is None
    assert body["events"][0]["url"] == "https://www.espn.com/soccer/match/_/gameId/12"
    assert "token=" not in result.content and "sports betting" not in result.content

    result = await registry.execute(call("list_sports_events", **args, status="all"), ctx)
    events = json.loads(result.content)["events"]
    assert [event["status"] for event in events] == ["finished", "upcoming", "canceled", "upcoming"]
    assert events[0]["participants"][0]["score"] == "0"
    assert "person@example.com" not in result.content
    assert safety.filter_answer("Скрытый текст", {"list_sports_events"}) == HIDDEN_ANSWER


async def test_espn_standings_keeps_groups_and_only_table_stats(tmp_path: Path) -> None:
    client = Mock(spec=EspnClient)
    client.fetch = AsyncMock(
        return_value={
            "children": [
                {
                    "name": "Eastern Conference",
                    "standings": {
                        "entries": [
                            {
                                "team": {"displayName": "Boston Celtics"},
                                "stats": [
                                    {"name": "wins", "value": 20},
                                    {"name": "unknown", "value": 999},
                                ],
                            }
                        ]
                    },
                },
            ],
        }
    )
    registry = ToolRegistry(sports_tools(client, WebSafetyPolicy(), ZoneInfo("UTC")))
    result = await registry.execute(
        call("get_sports_standings", sport="basketball", league="nba", season=2027),
        ToolContext(task=Task(text="Таблица NBA"), workdir=tmp_path),
    )
    assert not result.is_error
    assert json.loads(result.content)["standings"] == [
        {"group": "Eastern Conference", "team": "Boston Celtics", "stats": {"wins": 20}}
    ]
    client.fetch.assert_awaited_once_with(
        "espn_standings", {"sport": "basketball", "league": "nba", "season": 2027}
    )
