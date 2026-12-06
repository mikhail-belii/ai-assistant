from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from assistant.app.bootstrap import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import Decision, RiskLevel, RunFinished, Task, ToolCall
from assistant.github import GitHubClient, GitHubError, github_intent
from assistant.github_repositories import GITHUB_REPOSITORIES_DB, GitHubRepositoryStore
from assistant.testing import FakeLLMClient, ScriptedApprovalHandler, reply_text, reply_tool_calls

_TOKEN = SecretStr("github_pat_test")
_OWNER = "test-user"
_REPO = "assistant-test-repo"
_PROMPT = f"Создай репозиторий с именем {_REPO}"
_URL = f"https://github.com/{_OWNER}/{_REPO}"


def _transport(requests: list[str], *, write_result: str = "success") -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer github_pat_test"
        assert request.url.host == "api.githubcopilot.com" and request.url.path == "/mcp/"
        assert {"get_me", "create_repository", "search_repositories"} <= set(
            request.headers["X-MCP-Tools"].split(",")
        )
        if request.method == "DELETE":
            assert request.headers["Mcp-Session-Id"] == "test-session"
            requests.append("disconnect")
            return httpx.Response(200)
        assert request.method == "POST"
        body = json.loads(request.content)
        method = body["method"]
        if method != "initialize":
            assert request.headers["Mcp-Session-Id"] == "test-session"
            assert request.headers["MCP-Protocol-Version"] == "2025-11-25"
        if method == "notifications/initialized":
            requests.append(method)
            return httpx.Response(202)
        if method == "initialize":
            requests.append(method)
            envelope = {
                "protocolVersion": "2025-11-25",
                "serverInfo": {"name": "github-mcp-server"},
            }
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": body["id"], "result": envelope},
                headers={"Mcp-Session-Id": "test-session"},
            )
        assert method == "tools/call"
        tool = body["params"]["name"]
        requests.append(tool)
        if tool == "get_me":
            result = {"structuredContent": {"login": _OWNER}}
        elif tool == "search_repositories":
            assert body["params"]["arguments"]["query"] == f"repo:{_OWNER}/{_REPO}"
            result = {
                "structuredContent": {
                    "items": [
                        {
                            "full_name": f"{_OWNER}/{_REPO}",
                            "default_branch": "main",
                            "private": write_result != "public",
                            "visibility": "public" if write_result == "public" else "private",
                        }
                    ]
                }
            }
        else:
            assert tool == "create_repository"
            assert body["params"]["arguments"] == {
                "name": _REPO,
                "description": "",
                "private": True,
                "autoInit": True,
            }
            if write_result == "timeout":
                raise httpx.ReadTimeout("simulated")
            result = {"content": [{"type": "text", "text": json.dumps({"id": "42", "url": _URL})}]}
        message = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            content=f": heartbeat\r\nevent: message\r\ndata: {message}\r\n\r\n",
        )

    return httpx.MockTransport(handle)


@pytest.mark.parametrize("confirm", [False, True])
async def test_plain_repository_request_with_github_mcp(tmp_path: Path, confirm: bool) -> None:
    requests: list[str] = []
    approvals: list[str] = []
    db = tmp_path / GITHUB_REPOSITORIES_DB
    llm = FakeLLMClient(
        [
            reply_tool_calls(
                ToolCall(
                    id="create",
                    name="github_create_repository",
                    arguments={"owner": _OWNER, "name": _REPO},
                )
            ),
            reply_text("Результат получен."),
        ]
    )

    class Approval:
        async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
            assert task.private_integration == "github"
            approvals.append(call.name)
            assert not requests
            if call.name == "github_access":
                return Decision.approve()
            return Decision.approve() if confirm else Decision.deny()

    settings = Settings.load(None, workdir=tmp_path, data_dir=tmp_path, memory_enabled=False)
    runtime = await build_runtime(
        settings,
        Plugins(
            llm=llm,
            github=GitHubClient(
                _TOKEN,
                (),
                repository_creation_owner=_OWNER,
                repository_store=GitHubRepositoryStore(db),
                transport=_transport(requests),
            ),
            owner_approval=Approval(),
        ),
    )
    async with runtime:
        await (await runtime.submit(Task(text=_PROMPT))).result()
    assert approvals == ["github_access", "github_create_repository"]
    assert GitHubRepositoryStore(db).repositories() == ((f"{_OWNER}/{_REPO}",) if confirm else ())
    if confirm:
        assert requests == [
            "initialize",
            "notifications/initialized",
            "get_me",
            "create_repository",
            "search_repositories",
            "disconnect",
        ]
    else:
        assert not requests


@pytest.mark.parametrize(
    ("write_result", "match"), [("public", "видимость"), ("timeout", "повтором")]
)
async def test_mcp_does_not_repeat_an_unconfirmed_write(write_result: str, match: str) -> None:
    requests: list[str] = []
    client = GitHubClient(
        _TOKEN,
        (),
        repository_creation_owner=_OWNER,
        transport=_transport(requests, write_result=write_result),
    )
    with pytest.raises(GitHubError, match=match):
        await client.create_repository(_OWNER, _REPO, private=True, description="")
    assert requests.count("create_repository") == 1


@pytest.mark.parametrize(
    "prompt",
    [
        _PROMPT,
        f"{_PROMPT} локально",
        "Какой последний коммит?",
        "Ветка main",
        "Обновление в списке веток",
        "Запушь изменения",
        "Подлей изменения в main",
        "Открой пул-реквест",
        "latest commit",
        "git status",
        "gh api user",
        "https://github.com/owner/project",
    ],
)
def test_github_intent_recognizes_terms_without_integration_name(prompt: str) -> None:
    assert github_intent(prompt)


@pytest.mark.parametrize(
    "prompt", ["Покажи календарь на завтра", "Пуш-уведомления в Telegram", "/github status"]
)
def test_github_intent_preserves_other_requests(prompt: str) -> None:
    assert not github_intent(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "Подтверждаю публикацию ревью",
        "Продолжай",
        "Слей",
        "Опубликуй ревью",
        "Да",
        "Ок",
    ],
)
def test_github_followup_recognizes_confirmations(prompt: str) -> None:
    assert github_intent(prompt, followup=True)
    assert not github_intent(prompt)


@pytest.mark.parametrize("prompt", ["Расскажи анекдот", "Покажи календарь на завтра"])
def test_github_followup_preserves_other_requests(prompt: str) -> None:
    assert not github_intent(prompt, followup=True)


async def test_github_confirmation_followup_keeps_private_history(tmp_path: Path) -> None:
    first_prompt = f"Сделай ревью PR в {_OWNER}/{_REPO}"
    llm = FakeLLMClient([reply_text("Ревью готово."), reply_text("Публикую ревью.")])
    seen: list[Task] = []

    class Approval:
        async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
            assert task.private_integration == "github"
            seen.append(task)
            return Decision.approve()

    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, data_dir=tmp_path, memory_enabled=False),
        Plugins(
            llm=llm,
            github=GitHubClient(_TOKEN, (f"{_OWNER}/{_REPO}",)),
            owner_approval=Approval(),
        ),
    )
    async with runtime:
        first = await runtime.submit(Task(text=first_prompt))
        await first.result()
        second = await runtime.submit(Task(text="Подтверждаю публикацию ревью"))
        second_result = await second.result()

    assert first.task.private_integration == "github"
    assert second.task.private_integration == "github"
    assert isinstance(second_result, RunFinished)
    assert [task.private_integration for task in seen] == ["github", "github"]
    assert all(spec.name.startswith("github_") for spec in llm.requests[1].tools)
    assert any(
        message.role == "user" and message.content == first_prompt
        for message in llm.requests[1].messages
    )
    assert any(
        message.role == "assistant" and message.content == "Ревью готово."
        for message in llm.requests[1].messages
    )


@pytest.mark.parametrize("prompt", ["Подтверждаю публикацию ревью", "да", "Продолжай"])
async def test_github_confirmation_without_private_history_stays_general(
    tmp_path: Path, prompt: str
) -> None:
    llm = FakeLLMClient([reply_text("Хорошо.")])
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, data_dir=tmp_path, memory_enabled=False),
        Plugins(llm=llm),
    )
    async with runtime:
        handle = await runtime.submit(Task(text=prompt))
        assert handle.task.private_integration is None
        result = await handle.result()

    assert isinstance(result, RunFinished)


async def test_unrelated_message_after_github_task_stays_general(tmp_path: Path) -> None:
    llm = FakeLLMClient([reply_text("Ревью готово."), reply_text("Анекдот.")])
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, data_dir=tmp_path, memory_enabled=False),
        Plugins(
            llm=llm,
            github=GitHubClient(_TOKEN, (f"{_OWNER}/{_REPO}",)),
            owner_approval=ScriptedApprovalHandler([Decision.approve()]),
        ),
    )
    async with runtime:
        first = await runtime.submit(Task(text=f"Сделай ревью PR в {_OWNER}/{_REPO}"))
        await first.result()
        second = await runtime.submit(Task(text="Расскажи анекдот"))
        assert second.task.private_integration is None
        await second.result()


@pytest.mark.parametrize(
    ("prompt", "configured"),
    [
        ("Используй MCP GitHub для работы с PR", True),
        ("Используй GitHub MCP для работы с PR", True),
        ("Доработай сортировку в репозитории owner/assistant-test-repo", True),
        ("Ветка main", True),
        ("Запушь изменения", True),
        ("/skill web-research Последний коммит в репозитории", True),
        (_PROMPT, False),
        ("Используй MCP GitHub", False),
    ],
)
async def test_github_requests_use_private_mcp_scope(
    tmp_path: Path, prompt: str, configured: bool
) -> None:
    llm = FakeLLMClient([reply_text("Интеграция проверена.")] if configured else [])
    requests: list[str] = []
    approvals: list[str] = []

    class Approval:
        async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
            assert task.private_integration == "github"
            approvals.append(call.name)
            return Decision.approve()

    github = (
        GitHubClient(
            _TOKEN,
            (),
            repository_creation_owner=_OWNER,
            transport=_transport(requests),
        )
        if configured
        else None
    )
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, data_dir=tmp_path, memory_enabled=False),
        Plugins(llm=llm, github=github, owner_approval=Approval()),
    )
    async with runtime:
        handle = await runtime.submit(Task(text=prompt))
        assert handle.task.private_integration == "github"
        outcome = await handle.result()
    assert isinstance(outcome, RunFinished)
    assert not requests
    if configured:
        assert approvals == ["github_access"]
        specs = {spec.name: spec.description for spec in llm.requests[0].tools}
        assert "официальный GitHub MCP" in specs["github_create_repository"]
        assert "run_command" not in specs and "web_search" not in specs
    else:
        assert "/github status" in outcome.answer
        assert not approvals and not llm.requests


async def test_autonomous_github_task_uses_private_scope_without_shell(tmp_path: Path) -> None:
    llm = FakeLLMClient([])
    runtime = await build_runtime(
        Settings.load(None, workdir=tmp_path, data_dir=tmp_path, memory_enabled=False),
        Plugins(llm=llm, github=GitHubClient(_TOKEN, (f"{_OWNER}/{_REPO}",))),
    )
    async with runtime:
        handle = await runtime.submit(Task(text="Сделай коммит", source="autonomous"))
        assert handle.task.private_integration == "github"
        outcome = await handle.result()
    assert isinstance(outcome, RunFinished) and "владельца" in outcome.answer
    assert not llm.requests
