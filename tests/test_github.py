from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from aiogram import Bot
from aiogram.types import LinkPreviewOptions, Message
from pydantic import SecretStr, ValidationError

from assistant.app import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import Decision, RiskLevel, RunFinished, Task, ToolCall
from assistant.github import GitHubClient, GitHubError
from assistant.github_workflows import WORKFLOW_PATH, WorkflowOptions
from assistant.harness import InMemorySessionStore, Policy, PolicySet
from assistant.interfaces.approval_prompt import format_approval
from assistant.interfaces.cli import CLI_SESSION_ID
from assistant.interfaces.commands import ChatState
from assistant.interfaces.telegram import TelegramInterface
from assistant.testing import FakeLLMClient, call, reply_text, reply_tool_calls
from assistant.tools_builtin.github import CreateRepositoryArgs, PublishWorkflowArgs

_REPO = "owner/project"
_TOKEN = "github_pat_test"
_ITEM = {"number": 15, "title": "Исправить сборку", "state": "open", "body": "Описание задачи"}
_PARENT = "a" * 40
_TREE = "b" * 40
_BLOB = hashlib.sha1(b"blob 10\0# Project\n", usedforsecurity=False).hexdigest()
_COMMIT = "e" * 40
_BRANCH = "feature/assistant-docs"
_WRITES = {"create_branch", "push_files", "create_pull_request", "create_repository", "issue_write"}


class _ToolFailure(Exception):
    pass


def _mcp_response(
    request: httpx.Request, handler: Callable[[str, dict[str, Any]], Any]
) -> httpx.Response:
    assert request.url == "https://api.githubcopilot.com/mcp/"
    assert request.headers["Authorization"] == f"Bearer {_TOKEN}"
    assert request.method == "POST"
    message = json.loads(request.content)
    if message["method"] == "notifications/initialized":
        return httpx.Response(202)
    if message["method"] == "initialize":
        result = {
            "protocolVersion": "2025-11-25",
            "serverInfo": {"name": "github-mcp-server"},
        }
    else:
        assert message["method"] == "tools/call"
        assert request.headers["MCP-Protocol-Version"] == "2025-11-25"
        name, arguments = message["params"]["name"], message["params"]["arguments"]
        assert name in request.headers["X-MCP-Tools"].split(",")
        try:
            data = handler(name, arguments)
        except _ToolFailure as error:
            result = {"isError": True, "content": [{"type": "text", "text": str(error)}]}
        else:
            if name == "get_file_contents":
                result = {"content": [{"type": "resource", "resource": {"text": data}}]}
            else:
                result = {"content": [{"type": "text", "text": json.dumps(data)}]}
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result})


def _repo_metadata(
    repository: str, *, branch: str = "main", visibility: str = "private"
) -> dict[str, Any]:
    return {
        "items": [
            {
                "full_name": repository,
                "default_branch": branch,
                "private": visibility != "public",
                "visibility": visibility,
            }
        ]
    }


class GitHubTransport:
    def __init__(self) -> None:
        self.requests: list[str] = []
        self.created_pull: dict[str, Any] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        return _mcp_response(request, self.call)

    def call(self, name: str, args: dict[str, Any]) -> Any:
        self.requests.append(name)
        assert f"{args['owner']}/{args['repo']}" == _REPO
        if name == "create_pull_request":
            assert args["draft"] is True
            assert args["head"] == "feature/calendar" and args["base"] == "main"
            self.created_pull = args
            return {"url": f"https://github.com/{_REPO}/pull/15"}
        if name == "pull_request_read":
            assert self.created_pull is not None and args["pullNumber"] == 15
            return {
                **_ITEM,
                "draft": True,
                "title": self.created_pull["title"],
                "head": {"ref": self.created_pull["head"]},
                "base": {"ref": self.created_pull["base"]},
            }
        if name == "issue_write":
            assert args["method"] == "create"
            assert args["title"] == "Одобренная задача" and args["body"] == "Текст issue"
            return {"url": f"https://github.com/{_REPO}/issues/15"}
        if name == "list_issues":
            return {"issues": [_ITEM], "pageInfo": {"hasNextPage": True, "endCursor": "next"}}
        if name == "issue_read":
            assert args["issue_number"] == 15
            return _ITEM
        if name == "actions_list":
            assert args["workflow_runs_filter"]["branch"] == "main"
            return {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "id": 17,
                        "name": "CI",
                        "status": "completed",
                        "conclusion": "success",
                        "created_at": "2026-11-30T11:00:00Z",
                    }
                ],
            }
        pytest.fail(f"Unexpected MCP tool: {name}")


class PullReviewTransport:
    def __init__(self) -> None:
        self.item = {
            **_ITEM,
            "draft": False,
            "merged": False,
            "user": {"login": "owner"},
            "head": {"ref": _BRANCH, "sha": _COMMIT},
            "base": {"ref": "main", "sha": _PARENT},
            "changed_files": 2,
        }
        self.writes: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        return _mcp_response(request, self.call)

    def call(self, name: str, args: dict[str, Any]) -> Any:
        if name == "get_me":
            return {"login": "owner"}
        assert f"{args['owner']}/{args['repo']}" == _REPO
        assert args["pullNumber"] == 15
        if name == "pull_request_read":
            if args["method"] == "get":
                return self.item
            if args["method"] == "get_files":
                assert args["page"] == 1 and args["perPage"] == 5
                return [
                    {"filename": "app.py", "additions": 1, "patch": "@@ -0,0 +1 @@\n+x = 1"},
                    {"filename": ".env", "patch": "+SuperPrivateData"},
                ]
            assert args["method"] == "get_check_runs"
            return {
                "total_count": 1,
                "check_runs": [{"name": "CI", "status": "completed", "conclusion": "success"}],
            }
        self.writes.append((name, args))
        if name == "pull_request_review_write":
            return {"message": "pull request review submitted successfully"}
        assert name == "merge_pull_request"
        self.item["merged"] = True
        return {"merged": True, "sha": _TREE}


@pytest.mark.parametrize("confirm_merge", [True, False])
async def test_github_reviews_and_merges_pr_only_after_approval(
    tmp_path: Path, confirm_merge: bool
) -> None:
    remote = PullReviewTransport()
    github = GitHubClient(
        SecretStr(_TOKEN), (_REPO,), transport=httpx.MockTransport(remote), write_enabled=True
    )
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("github_review_pull", repository=_REPO, number=15)),
            reply_tool_calls(
                call(
                    "github_submit_pull_review",
                    repository=_REPO,
                    number=15,
                    head_sha=_COMMIT,
                    body="CI прошёл. В диффе нет замечаний.",
                )
            ),
            reply_tool_calls(
                call(
                    "github_merge_pull",
                    repository=_REPO,
                    number=15,
                    base="main",
                    base_sha=_PARENT,
                    head_sha=_COMMIT,
                    method="squash",
                )
            ),
            reply_text("Результат получен."),
        ]
    )
    approval = Mock(
        request=AsyncMock(
            side_effect=[
                Decision.approve(),
                Decision.approve(),
                Decision.approve() if confirm_merge else Decision.deny("отказ владельца"),
            ]
        )
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(
            llm=llm,
            github=github,
            owner_approval=approval,
            policies=PolicySet(owner=Policy(approval_required_from=None)),
        ),
    )
    async with runtime:
        result = await (
            await runtime.submit(
                Task(text=f"Проведи ревью PR #15 в {_REPO}, опубликуй его и слей PR в main.")
            )
        ).result()
    assert isinstance(result, RunFinished)
    review_result = next(
        message.content for message in llm.requests[1].messages if message.role == "tool"
    )
    assert "app.py" in review_result and "+x = 1" in review_result and "success" in review_result
    assert "SuperPrivateData" not in review_result
    assert [entry.args[1].name for entry in approval.request.await_args_list] == [
        "github_access",
        "github_submit_pull_review",
        "github_merge_pull",
    ]
    review_prompt = format_approval(*approval.request.await_args_list[1].args)
    assert "Комментарий" in review_prompt and "В диффе нет замечаний." in review_prompt
    merge_prompt = format_approval(*approval.request.await_args_list[2].args)
    assert (
        "#15" in merge_prompt
        and "Целевая ветка — main" in merge_prompt
        and "squash" in merge_prompt
    )
    assert _COMMIT in merge_prompt and _PARENT in merge_prompt
    assert remote.writes[0] == (
        "pull_request_review_write",
        {
            "owner": "owner",
            "repo": "project",
            "pullNumber": 15,
            "method": "create",
            "commitID": _COMMIT,
            "event": "COMMENT",
            "body": "CI прошёл. В диффе нет замечаний.",
        },
    )
    if confirm_merge:
        assert remote.writes[1] == (
            "merge_pull_request",
            {
                "owner": "owner",
                "repo": "project",
                "pullNumber": 15,
                "merge_method": "squash",
                "expectedHeadSha": _COMMIT,
            },
        )
    else:
        assert len(remote.writes) == 1


async def test_github_refuses_stale_merge_and_self_approval() -> None:
    remote = PullReviewTransport()
    github = GitHubClient(
        SecretStr(_TOKEN), (_REPO,), transport=httpx.MockTransport(remote), write_enabled=True
    )
    with pytest.raises(GitHubError, match=r"целев.*измени"):
        await github.merge_pull(
            _REPO, 15, base="release", base_sha=_PARENT, head_sha=_COMMIT, method="merge"
        )
    with pytest.raises(GitHubError, match="новый коммит"):
        await github.merge_pull(
            _REPO, 15, base="main", base_sha=_TREE, head_sha=_COMMIT, method="merge"
        )
    with pytest.raises(GitHubError, match="другой коммит"):
        await github.submit_pull_review(
            "task", _REPO, 15, head_sha=_TREE, event="COMMENT", body="Ревью."
        )
    with pytest.raises(GitHubError, match="COMMENT"):
        await github.submit_pull_review(
            "task", _REPO, 15, head_sha=_COMMIT, event="APPROVE", body="Ревью."
        )
    with pytest.raises(GitHubError, match="изменилась"):
        await github.review_pull(_REPO, 15, 2, expected_head_sha=_TREE, expected_base_sha=_PARENT)
    assert remote.writes == []


class GitDataTransport:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.branch = _BRANCH
        self.branch_exists = False
        self.branch_sha = _PARENT
        self.head = _PARENT
        self.move_on_tree = False
        self.expected_message = "Update docs"
        self.expected_files = [
            {"path": "README.md", "content": "# Updated\n"},
            {"path": "examples/demo.py", "content": "x = 1\n"},
        ]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        return _mcp_response(request, self.call)

    def call(self, name: str, args: dict[str, Any]) -> Any:
        self.calls.append(name)
        if name == "search_repositories":
            assert args["query"] == f"repo:{_REPO}"
            return _repo_metadata(_REPO)
        assert f"{args['owner']}/{args['repo']}" == _REPO
        if name == "get_commit":
            ref = args["sha"]
            if ref == "refs/heads/main":
                return {"sha": self.head}
            assert ref == f"refs/heads/{self.branch}"
            if not self.branch_exists:
                raise _ToolFailure("No commit found for SHA")
            return {"sha": self.branch_sha}
        if name == "get_repository_tree":
            assert args["tree_sha"] == _PARENT
            if self.move_on_tree:
                self.head = "f" * 40
            return {
                "sha": _TREE,
                "tree": [
                    {"path": "README.md", "mode": "100644", "type": "blob", "sha": _BLOB},
                    {"path": ".env", "mode": "100644", "type": "blob", "sha": _BLOB},
                    {"path": "link.txt", "mode": "120000", "type": "blob", "sha": _BLOB},
                ],
            }
        if name == "get_file_contents":
            assert args["sha"] == _PARENT and args["path"] == "README.md"
            return "# Project\n"
        if name == "create_branch":
            assert args["branch"] == self.branch and args["from_branch"] == "main"
            assert not self.branch_exists
            self.branch_exists = True
            return {"ref": f"refs/heads/{self.branch}", "object": {"sha": self.branch_sha}}
        if name == "push_files":
            assert args["branch"] == self.branch and self.branch_exists
            assert args["files"] == self.expected_files and args["message"] == self.expected_message
            self.branch_sha = _COMMIT
            return {"ref": f"refs/heads/{self.branch}", "object": {"sha": _COMMIT}}
        pytest.fail(f"Unexpected Git MCP tool: {name}")


async def test_github_reads_in_cli_and_telegram_in_an_isolated_session(tmp_path: Path) -> None:
    remote = GitHubTransport()
    github = GitHubClient(SecretStr(_TOKEN), (_REPO,), transport=httpx.MockTransport(remote))
    sessions = InMemorySessionStore()
    approval = Mock(request=AsyncMock(return_value=Decision.approve()))
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("github_list_items", repository=_REPO, kind="issues")),
            reply_text("Есть issue 15."),
            reply_tool_calls(
                call("github_get_item", repository=_REPO, kind="issues", number=15),
                call("github_list_runs", repository=_REPO, branch="main"),
            ),
            reply_text("CI прошёл."),
            reply_tool_calls(call("github_list_repositories")),
            reply_text("Обычный ответ."),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False, trace_capture_content=True),
        Plugins(llm=llm, github=github, owner_approval=approval, session_store=sessions),
    )
    bot = Mock(spec=Bot, send_message=AsyncMock())
    telegram = TelegramInterface(bot, owner_id=42, console_approval=approval)
    async with runtime:
        cli = await runtime.submit(Task(text="Покажи issues в GitHub", session_id=CLI_SESSION_ID))
        await cli.result()
        handler = telegram._message_handler(  # pyright: ignore[reportPrivateUsage]
            runtime, ChatState(session_id=CLI_SESSION_ID)
        )
        incoming = Mock(spec=Message, chat=Mock(id=42), text="/github@bot status")
        await handler(incoming)
        incoming.text = "/github@bot ask Покажи номер 15 и CI"
        await handler(incoming)
        await (
            await runtime.submit(Task(text="Обычный запрос", session_id=CLI_SESSION_ID))
        ).result()

    result = next(json.loads(msg.content) for msg in llm.requests[1].messages if msg.role == "tool")
    assert [item["number"] for item in result["items"]] == [15]
    assert result["next_page"] == 2
    assert any(msg.content == "Есть issue 15." for msg in llm.requests[2].messages)
    assert all(
        spec.name.startswith("github_") and "create" not in spec.name
        for spec in llm.requests[0].tools
    )
    assert all(not spec.name.startswith("github_") for spec in llm.requests[4].tools)
    assert all(
        "Исправить сборку" not in msg.content and "CI прошёл." not in msg.content
        for msg in llm.requests[4].messages
    )
    assert all(_TOKEN not in msg.content for request in llm.requests for msg in request.messages)
    assert len(remote.requests) == 3
    assert approval.request.await_count == 2
    bot.send_message.assert_any_await(
        42, "GitHub MCP настроен. Режим — чтение. Команда запроса — /github ask <вопрос>."
    )
    bot.send_message.assert_any_await(
        42, "CI прошёл.", link_preview_options=LinkPreviewOptions(is_disabled=True)
    )
    assert not (tmp_path / ".assistant" / "traces" / f"{cli.task.id}.jsonl").exists()


async def test_github_writes_use_confirmed_payload_and_are_not_duplicated(tmp_path: Path) -> None:
    remote = GitHubTransport()
    github = GitHubClient(
        SecretStr(_TOKEN), (_REPO,), transport=httpx.MockTransport(remote), write_enabled=True
    )
    approval = Mock(
        request=AsyncMock(
            side_effect=[
                Decision.approve(),
                Decision.deny(),
                Decision.approve(),
                Decision.approve(),
                Decision.approve(),
                Decision.approve(),
                Decision.approve(),
            ]
        )
    )
    draft = {
        "repository": _REPO,
        "title": "Проверка",
        "body": "Проверьте календарь",
        "head": "feature/calendar",
        "base": "main",
    }
    llm = FakeLLMClient(
        [
            reply_tool_calls(call("github_create_issue", repository=_REPO, title="Задача")),
            reply_text("Отклонено."),
            reply_tool_calls(
                call("github_create_draft_pull", call_id="one", **draft),
                call("github_create_draft_pull", call_id="two", **draft),
            ),
            reply_text("Открыт черновик."),
            reply_tool_calls(
                call(
                    "github_create_issue",
                    repository=_REPO,
                    title=" Одобренная задача ",
                    body="Текст issue",
                )
            ),
            reply_text("Issue создано."),
        ]
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(
            llm=llm,
            github=github,
            owner_approval=approval,
            policies=PolicySet(owner=Policy(approval_required_from=None)),
        ),
    )
    async with runtime:
        denied = await runtime.submit(Task(text="Создай issue"))
        await denied.result()
        assert not remote.requests
        handle = await runtime.submit(Task(text="Открой черновик pull request"))
        result = await handle.result()
        issue = await runtime.submit(Task(text="Создай issue с одобренным текстом"))
        assert isinstance(await issue.result(), RunFinished)

    assert isinstance(result, RunFinished) and result.answer == "Открыт черновик."
    assert [name for name in remote.requests if name in _WRITES] == [
        "create_pull_request",
        "issue_write",
    ]
    assert approval.request.await_count == 7
    task, tool_call, risk = approval.request.await_args_list[3].args
    prompt = format_approval(task, tool_call, risk)
    assert "черновик" in prompt and _REPO in prompt and "feature/calendar" in prompt
    assert "Проверьте календарь" in prompt
    assert _TOKEN not in prompt


async def test_github_rejects_outside_repositories_and_redirects() -> None:
    requests: list[httpx.Request] = []

    def redirect(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(301, headers={"Location": "https://different.invalid/private"})

    github = GitHubClient(SecretStr(_TOKEN), (_REPO,), transport=httpx.MockTransport(redirect))
    with pytest.raises(GitHubError, match="списке разрешённых"):
        await github.get_item("other/project", "issues", 1)
    assert not requests
    with pytest.raises(GitHubError, match="перенаправил"):
        await github.get_item(_REPO.upper(), "issues", 1)
    assert len(requests) == 1 and requests[0].url.host == "api.githubcopilot.com"


async def test_github_configuration_enables_read_only_tools_by_default(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        f'ASSISTANT_GITHUB_TOKEN={_TOKEN}\nASSISTANT_GITHUB_REPOSITORIES=["{_REPO}"]\n',
        encoding="utf-8",
    )
    settings = Settings.load(dotenv, workdir=tmp_path, memory_enabled=False)
    runtime = await build_runtime(settings, Plugins(llm=FakeLLMClient([])))
    assert runtime.agent.tools.get("github_list_repositories") is not None
    assert runtime.agent.tools.get("github_create_issue") is None
    assert runtime.agent.tools.get("github_create_draft_pull") is None
    assert runtime.agent.tools.get("github_create_pull") is None
    assert runtime.agent.tools.get("github_list_files") is not None
    assert runtime.agent.tools.get("github_read_file") is not None
    assert runtime.agent.tools.get("github_publish_commit") is None
    assert runtime.agent.tools.get("github_create_repository") is None
    assert runtime.agent.tools.get("github_publish_workflow") is None


async def test_repository_creation_can_be_configured_without_existing_repositories(
    tmp_path: Path,
) -> None:
    settings = Settings.load(
        None,
        workdir=tmp_path,
        data_dir=tmp_path,
        memory_enabled=False,
        github_token=SecretStr(_TOKEN),
        github_repository_creation_owner="owner",
        github_workflow_write_enabled=True,
    )
    runtime = await build_runtime(settings, Plugins(llm=FakeLLMClient([])))
    assert runtime.agent.tools.get("github_create_repository") is not None
    assert runtime.agent.tools.get("github_allow_repository") is not None
    assert runtime.agent.tools.get("github_publish_workflow") is not None


async def test_github_redacts_credentials_in_remote_metadata() -> None:
    secret = "github_pat_examplecredential"

    def transport(request: httpx.Request) -> httpx.Response:
        return _mcp_response(
            request, lambda name, args: {**_ITEM, "title": secret, "body": f"Example: {secret}"}
        )

    client = GitHubClient(SecretStr(_TOKEN), (_REPO,), transport=httpx.MockTransport(transport))
    result = await client.get_item(_REPO, "issues", 15)
    assert secret not in str(result)
    assert result["title"] == result["body"] == "[Скрыто: похоже на секрет]"


async def test_github_owner_reads_code_and_confirms_new_branch_commit(tmp_path: Path) -> None:
    transport = GitDataTransport()
    github = GitHubClient(
        SecretStr(_TOKEN),
        (_REPO,),
        code_write_enabled=True,
        transport=httpx.MockTransport(transport),
    )
    payload = {
        "repository": _REPO,
        "base": "main",
        "base_sha": _PARENT,
        "branch": _BRANCH,
        "message": "Update docs",
        "files": [
            {"path": "README.md", "content": "# Updated\n"},
            {"path": "examples/demo.py", "content": "x = 1\n"},
        ],
    }
    llm = FakeLLMClient(
        [
            reply_tool_calls(
                call("github_list_files", repository=_REPO),
                call("github_read_file", repository=_REPO, path="README.md"),
            ),
            reply_text("README прочитан."),
            reply_tool_calls(
                ToolCall(id="denied-commit", name="github_publish_commit", arguments=payload)
            ),
            reply_text("Публикация отклонена."),
            reply_tool_calls(
                ToolCall(id="approved-commit", name="github_publish_commit", arguments=payload)
            ),
            reply_text("Ветка с коммитом опубликована."),
        ]
    )
    approval = Mock(
        request=AsyncMock(
            side_effect=[
                Decision.approve(),
                Decision.approve(),
                Decision.deny(),
                Decision.approve(),
                Decision.approve(),
            ]
        )
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(llm=llm, github=github, owner_approval=approval),
    )
    async with runtime:
        await (await runtime.submit(Task(text="Прочитай README в GitHub"))).result()
        await (await runtime.submit(Task(text="/github ask Опубликуй коммит"))).result()
        assert not any(name in _WRITES for name in transport.calls)
        result = await (await runtime.submit(Task(text="/github ask Опубликуй коммит"))).result()

    assert isinstance(result, RunFinished) and result.answer == "Ветка с коммитом опубликована."
    assert [name for name in transport.calls if name in _WRITES] == ["create_branch", "push_files"]
    tree_msg, file_msg = [
        json.loads(msg.content) for msg in llm.requests[1].messages if msg.role == "tool"
    ]
    assert tree_msg["entries"] == [{"name": "README.md", "type": "blob"}]
    assert file_msg["content"] == "# Project\n" and file_msg["commit_sha"] == _PARENT
    task, tool_call, risk = approval.request.await_args_list[-1].args
    prompt = format_approval(task, tool_call, risk)
    assert _BRANCH in prompt and _PARENT in prompt and "# Updated" in prompt
    assert "настроенные автоматизации" in prompt


async def test_github_preserves_existing_branches_and_rejects_stale_base() -> None:
    transport = GitDataTransport()
    github = GitHubClient(
        SecretStr(_TOKEN),
        (_REPO,),
        code_write_enabled=True,
        transport=httpx.MockTransport(transport),
    )

    async def publish() -> dict[str, object]:
        return await github.publish_commit(
            _REPO,
            base="main",
            base_sha=_PARENT,
            branch=_BRANCH,
            message="Update docs",
            files={"README.md": "# Updated\n", "examples/demo.py": "x = 1\n"},
        )

    transport.branch_exists = True
    with pytest.raises(GitHubError, match="Ветка уже существует"):
        await publish()
    transport.branch_exists = False
    transport.head = "f" * 40
    with pytest.raises(GitHubError, match="Исходная ветка изменилась"):
        await publish()
    assert not any(name in _WRITES for name in transport.calls)
    transport.head = _PARENT
    transport.move_on_tree = True
    with pytest.raises(GitHubError, match="Исходная ветка изменилась"):
        await publish()
    assert not any(name in _WRITES for name in transport.calls)
    assert not transport.branch_exists
    transport.head = _PARENT
    transport.move_on_tree = False
    transport.branch_sha = "f" * 40
    with pytest.raises(GitHubError, match="SHA созданной ветки"):
        await publish()
    assert [name for name in transport.calls if name in _WRITES] == ["create_branch"]


async def test_github_code_read_rejects_protected_paths_and_links() -> None:
    transport = GitDataTransport()
    github = GitHubClient(SecretStr(_TOKEN), (_REPO,), transport=httpx.MockTransport(transport))
    with pytest.raises(ValueError, match="секретами"):
        await github.read_file(_REPO, "main", ".env", 1)
    assert not transport.calls
    with pytest.raises(GitHubError, match="обычному файлу"):
        await github.read_file(_REPO, "main", "link.txt", 1)
    assert "get_file_contents" not in transport.calls


@pytest.mark.parametrize("account", ["owner", "member"])
async def test_create_repository_respects_local_owner_and_reports_visibility(account: str) -> None:
    requests: list[str] = []

    def tool(name: str, args: dict[str, Any]) -> Any:
        requests.append(name)
        if name == "get_me":
            return {"login": account}
        if name == "create_repository":
            expected = {
                "name": "new-project",
                "description": "CI",
                "private": True,
                "autoInit": True,
            }
            if account != "owner":
                expected["organization"] = "owner"
            assert args == expected
            return {"url": "https://github.com/owner/new-project"}
        assert name == "search_repositories" and args["query"] == "repo:owner/new-project"
        return _repo_metadata("Owner/new-project")

    def transport(request: httpx.Request) -> httpx.Response:
        return _mcp_response(request, tool)

    client = GitHubClient(
        SecretStr(_TOKEN),
        (),
        repository_creation_owner="owner",
        transport=httpx.MockTransport(transport),
    )
    with pytest.raises(GitHubError, match="отключено"):
        await client.create_repository("outside", "new-project", private=True, description="")
    assert requests == []

    result = await client.create_repository("Owner", "new-project", private=True, description="CI")
    assert result == {
        "repository": "owner/new-project",
        "private": True,
        "default_branch": "main",
        "allowed": False,
        "url": "https://github.com/owner/new-project",
    }
    assert client.repositories == ()


@pytest.mark.parametrize("unexpected", [None, "internal"])
async def test_create_repository_rejects_unconfirmed_result(unexpected: str | None) -> None:
    def tool(name: str, args: dict[str, Any]) -> Any:
        if name == "get_me":
            return {"login": "owner"}
        if name == "create_repository":
            if unexpected is None:
                raise httpx.ReadTimeout("test")
            return {"url": "https://github.com/owner/new-project"}
        assert name == "search_repositories"
        return _repo_metadata("owner/new-project", visibility=unexpected or "private")

    def transport(request: httpx.Request) -> httpx.Response:
        return _mcp_response(request, tool)

    client = GitHubClient(
        SecretStr(_TOKEN),
        (),
        repository_creation_owner="owner",
        transport=httpx.MockTransport(transport),
    )
    with pytest.raises(GitHubError, match=r"[Пп]роверьте"):
        await client.create_repository("owner", "new-project", private=True, description="")


class WorkflowTransport(GitDataTransport):
    existing_file: str | None = None
    directory_mode = "040000"
    default_branch = "main"

    def __init__(self) -> None:
        super().__init__()
        self.yaml = ""

    def call(self, name: str, args: dict[str, Any]) -> Any:
        if name == "search_repositories":
            return _repo_metadata(_REPO, branch=self.default_branch)
        if name == "get_repository_tree" and self.existing_file:
            segments = self.existing_file.split("/")
            sha = args["tree_sha"]
            if sha == _PARENT:
                mode = self.directory_mode
                kind = "tree" if mode == "040000" else "blob"
                item = {"path": segments[0], "mode": mode, "type": kind, "sha": "1" * 40}
            elif sha == "1" * 40:
                item = {"path": segments[1], "mode": "040000", "type": "tree", "sha": "2" * 40}
            else:
                assert sha == "2" * 40
                item = {"path": segments[2], "mode": "100644", "type": "blob", "sha": _BLOB}
            return {"sha": _TREE, "tree": [item]}
        if name == "push_files":
            (file,) = args["files"]
            assert file["path"] == WORKFLOW_PATH
            self.yaml = file["content"]
            self.expected_files = [file]
            self.expected_message = args["message"]
        return super().call(name, args)


async def test_new_github_mutations_require_separate_owner_decisions(tmp_path: Path) -> None:
    remote = WorkflowTransport()
    created_repos: list[str] = []

    def tool(name: str, args: dict[str, Any]) -> Any:
        if name == "get_me":
            return {"login": "owner"}
        if name == "create_repository":
            assert args == {"name": "demo", "description": "", "private": True, "autoInit": True}
            created_repos.append("demo")
            return {"url": "https://github.com/owner/demo"}
        if name == "search_repositories" and args["query"] == "repo:owner/demo":
            return _repo_metadata("owner/demo")
        return remote.call(name, args)

    def transport(request: httpx.Request) -> httpx.Response:
        return _mcp_response(request, tool)

    create = ToolCall(
        id="create", name="github_create_repository", arguments={"owner": "owner", "name": "demo"}
    )
    workflow = call(
        "github_publish_workflow",
        repository=_REPO,
        branch=_BRANCH,
        base="main",
        base_sha=_PARENT,
        workflow={"trigger": "default-branch-push", "checks": ["tests", "lint"]},
    )
    llm = FakeLLMClient(
        [
            reply_tool_calls(create),
            reply_text("Отклонено."),
            reply_tool_calls(create),
            reply_text("Репозиторий создан."),
            reply_tool_calls(workflow),
            reply_text("Отклонено."),
            reply_tool_calls(workflow),
            reply_text("Ветка опубликована."),
        ]
    )
    previews: list[str] = []

    class Approval:
        async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
            if call.name == "github_access":
                return Decision.approve()
            assert risk == RiskLevel.DANGEROUS
            previews.append(format_approval(task, call, risk))
            return Decision.approve() if len(previews) in {2, 4} else Decision.deny()

    runtime = await build_runtime(
        Settings.load(
            None,
            workdir=tmp_path,
            data_dir=tmp_path,
            memory_enabled=False,
            github_token=SecretStr(_TOKEN),
            github_repositories=(_REPO,),
            github_repository_creation_owner="owner",
            github_workflow_write_enabled=True,
        ),
        Plugins(
            llm=llm,
            github=GitHubClient(
                SecretStr(_TOKEN),
                (_REPO,),
                repository_creation_owner="owner",
                workflow_write_enabled=True,
                transport=httpx.MockTransport(transport),
            ),
            owner_approval=Approval(),
            policies=PolicySet(owner=Policy(approval_required_from=None)),
        ),
    )
    async with runtime:
        for index, prompt in enumerate(
            (
                "Создай репозиторий demo в GitHub",
                "/github ask Создай репозиторий demo",
                "Настрой GitHub Actions для owner/project",
                "/github ask Добавь CI",
            )
        ):
            result = await (await runtime.submit(Task(text=prompt))).result()
            assert isinstance(result, RunFinished)
            assert (
                len(created_repos) + sum(name in _WRITES for name in remote.calls)
                == (0, 1, 1, 3)[index]
            )
    assert "Видимость — закрытый" in previews[1] and "Владелец — owner" in previews[1]
    assert "при push в main" in previews[3]
    assert remote.yaml.splitlines() == [
        line.removeprefix("    ") for line in previews[3].splitlines() if line.startswith("    ")
    ]
    assert "branches: ['main']" in remote.yaml and "persist-credentials: false" in remote.yaml
    assert created_repos == ["demo"]
    assert [name for name in remote.calls if name in _WRITES] == ["create_branch", "push_files"]


@pytest.mark.parametrize(
    ("file", "mode", "default_branch", "match"),
    [
        (WORKFLOW_PATH, "040000", "main", "уже существует"),
        (WORKFLOW_PATH.upper(), "040000", "main", "похожим именем"),
        (WORKFLOW_PATH, "120000", "main", "не является каталогом"),
        (None, "040000", "protected", "Основная ветка изменилась"),
    ],
)
async def test_workflow_refuses_existing_files_and_wrong_base(
    file: str | None, mode: str, default_branch: str, match: str
) -> None:
    remote = WorkflowTransport()
    remote.existing_file, remote.directory_mode, remote.default_branch = file, mode, default_branch
    with pytest.raises(GitHubError, match=match):
        await _publish_workflow(remote)
    assert not any(name in _WRITES for name in remote.calls)


async def _publish_workflow(remote: WorkflowTransport) -> dict[str, object]:
    client = GitHubClient(
        SecretStr(_TOKEN),
        (_REPO,),
        workflow_write_enabled=True,
        transport=httpx.MockTransport(remote),
    )
    return await client.publish_workflow(
        _REPO,
        base="main",
        base_sha=_PARENT,
        branch=_BRANCH,
        workflow=WorkflowOptions(),
    )


async def test_workflow_with_stale_base_never_publishes_branch() -> None:
    remote = WorkflowTransport()
    remote.move_on_tree = True
    with pytest.raises(GitHubError, match="ветка изменилась"):
        await _publish_workflow(remote)
    assert not remote.branch_exists
    assert not remote.yaml


def test_workflow_input_cannot_add_yaml_steps_or_alter_push_filter() -> None:
    base_args = {"repository": _REPO, "base": "main", "base_sha": _PARENT, "branch": _BRANCH}
    with pytest.raises(ValidationError, match="Extra inputs"):
        PublishWorkflowArgs.model_validate({**base_args, "workflow": {"run": "custom command"}})
    with pytest.raises(ValidationError, match="только ручной запуск"):
        PublishWorkflowArgs.model_validate(
            {
                **base_args,
                "base": "main+other",
                "workflow": {"trigger": "default-branch-push"},
            }
        )
    with pytest.raises(ValidationError):
        CreateRepositoryArgs.model_validate({"owner": "owner", "name": "demo", "auto_init": False})


@pytest.mark.parametrize("approve_pr", [True, False])
async def test_one_github_request_publishes_kotlin_and_opens_regular_pr(
    tmp_path: Path, approve_pr: bool
) -> None:
    branch = "pr-test-branch"
    kotlin = (
        "fun insertionSort(values: IntArray) {\n"
        "    for (i in 1 until values.size) {\n"
        "        val current = values[i]\n"
        "        var j = i - 1\n"
        "        while (j >= 0 && values[j] > current) {\n"
        "            values[j + 1] = values[j]\n"
        "            j--\n"
        "        }\n"
        "        values[j + 1] = current\n"
        "    }\n"
        "}\n"
    )
    title = "Add Kotlin insertion sort"
    files = [{"path": "InsertionSort.kt", "content": kotlin}]
    pull = {
        "repository": _REPO,
        "title": title,
        "body": "Adds an insertion sort example.",
        "head": branch,
        "base": "main",
    }

    class Transport(GitDataTransport):
        def call(self, name: str, args: dict[str, Any]) -> Any:
            if name == "create_pull_request":
                assert self.branch_exists and self.branch_sha == _COMMIT
                self.calls.append(name)
                expected = {key: value for key, value in pull.items() if key != "repository"}
                assert args == expected | {"draft": False, "owner": "owner", "repo": "project"}
                return {"url": f"https://github.com/{_REPO}/pull/15"}
            if name == "pull_request_read":
                return {
                    **_ITEM,
                    "draft": False,
                    "title": title,
                    "head": {"ref": branch},
                    "base": {"ref": "main"},
                }
            return super().call(name, args)

    transport = Transport()
    transport.branch = branch
    transport.expected_files = files
    transport.expected_message = title
    approvals: list[str] = []

    class Approval:
        async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
            assert task.private_integration == "github"
            approvals.append(call.name)
            if call.name == "github_create_pull":
                assert transport.branch_exists
                text = format_approval(task, call, risk)
                assert "Открыть pull request для ревью" in text
                assert f"Из ветки {branch} в main" in text
                return Decision.approve() if approve_pr else Decision.deny()
            return Decision.approve()

    llm = FakeLLMClient(
        [
            reply_tool_calls(call("run_command", command="git status")),
            reply_tool_calls(call("github_list_files", repository=_REPO, branch="main")),
            reply_tool_calls(
                call(
                    "github_publish_commit",
                    repository=_REPO,
                    base="main",
                    base_sha=_PARENT,
                    branch=branch,
                    message=title,
                    files=files,
                )
            ),
            reply_tool_calls(call("github_create_pull", **pull)),
            reply_text("Результат получен."),
        ]
    )
    github = GitHubClient(
        SecretStr(_TOKEN),
        (_REPO,),
        code_write_enabled=True,
        write_enabled=True,
        transport=httpx.MockTransport(transport),
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, memory_enabled=False),
        Plugins(
            llm=llm,
            github=github,
            owner_approval=Approval(),
            policies=PolicySet(owner=Policy(approval_required_from=None)),
        ),
    )
    async with runtime:
        result = await (
            await runtime.submit(
                Task(
                    text=f"Создай ветку {branch} в {_REPO}, "
                    "закоммить сортировку на Kotlin, запушь и открой PR в main."
                )
            )
        ).result()
    assert isinstance(result, RunFinished)
    assert approvals == ["github_access", "github_publish_commit", "github_create_pull"]
    assert all(spec.name.startswith("github_") for spec in llm.requests[0].tools)
    assert any(
        msg.role == "tool" and "только инструменты выбранной интеграции" in msg.content
        for msg in llm.requests[1].messages
    )
    expected = (
        ["create_branch", "push_files", "create_pull_request"]
        if approve_pr
        else ["create_branch", "push_files"]
    )
    assert [name for name in transport.calls if name in _WRITES] == expected


async def test_github_permission_error_names_the_required_token_permissions() -> None:
    def fail(name: str, args: dict[str, Any]) -> Any:
        assert name == "get_commit" and args["sha"] == "refs/heads/main"
        raise _ToolFailure("Resource not accessible by personal access token")

    def transport(request: httpx.Request) -> httpx.Response:
        return _mcp_response(request, fail)

    github = GitHubClient(SecretStr(_TOKEN), (_REPO,), transport=httpx.MockTransport(transport))
    with pytest.raises(GitHubError, match="Contents — Read"):
        await github.list_files(_REPO, "main", "", 0)
