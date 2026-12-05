from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from assistant.app.bootstrap import Plugins, build_runtime
from assistant.config import Settings
from assistant.core.contracts import Decision, RiskLevel, Task, ToolCall
from assistant.github import GitHubClient, GitHubError, github_intent
from assistant.github_repositories import GITHUB_REPOSITORIES_DB, GitHubRepositoryStore
from assistant.harness import Policy, PolicySet
from assistant.interfaces.approval_prompt import format_approval
from assistant.testing import FakeLLMClient, call, reply_text, reply_tool_calls

_TOKEN = SecretStr("github_pat_test")
_REPO = "Example/project"
_REQUEST = f"Разреши доступ к репозиторию {_REPO}"


@pytest.mark.parametrize("confirm", [False, True])
async def test_repository_grant_is_persistent_and_requires_specific_approval(
    tmp_path: Path, confirm: bool
) -> None:
    db = tmp_path / GITHUB_REPOSITORIES_DB
    backend = GitHubRepositoryStore(db)
    approvals: list[str] = []
    settings = Settings.load(None, workdir=tmp_path, data_dir=tmp_path, memory_enabled=False)
    client = GitHubClient(_TOKEN, (), repository_store=backend)
    fake = FakeLLMClient(
        [
            reply_tool_calls(call("github_allow_repository", repository=_REPO)),
            reply_text("Решение получено."),
            reply_tool_calls(call("github_list_repositories")),
            reply_text("Список получен."),
        ]
    )

    class Approval:
        async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
            assert task.private_integration == "github"
            approvals.append(call.name)
            if call.name == "github_access":
                return Decision.approve()
            assert task.interface == "telegram"
            assert risk == RiskLevel.DANGEROUS
            assert call.arguments == {"repository": _REPO}
            preview = format_approval(task, call, risk)
            assert _REPO in preview and "будущих запросов" in preview
            assert not backend.repositories()
            return Decision.approve() if confirm else Decision.deny("истекло время подтверждения")

    runtime = await build_runtime(
        settings,
        Plugins(
            llm=fake,
            github=client,
            owner_approval=Approval(),
            policies=PolicySet(owner=Policy(approval_required_from=None)),
        ),
    )
    async with runtime:
        await (
            await runtime.submit(Task(text=_REQUEST, interface="telegram", session_id="console"))
        ).result()
        await (
            await runtime.submit(
                Task(
                    text="Покажи список репозиториев GitHub", interface="cli", session_id="console"
                )
            )
        ).result()
    assert approvals == ["github_access", "github_allow_repository", "github_access"]
    expected = [_REPO] if confirm else []
    listed = [
        json.loads(msg.content)["repositories"]
        for msg in fake.requests[-1].messages
        if msg.role == "tool" and '"repositories"' in msg.content
    ]
    assert listed == [expected]
    restored = GitHubClient(_TOKEN, ("owner/static",), repository_store=GitHubRepositoryStore(db))
    assert restored.repositories == ("owner/static", *expected)
    if confirm:
        assert restored.resolve_repository(_REPO.lower()) == _REPO
        assert await restored.allow_repository(_REPO.upper()) == _REPO
        assert restored.repositories == ("owner/static", _REPO)
    else:
        with pytest.raises(GitHubError, match="отсутствует"):
            restored.resolve_repository(_REPO)


def test_repository_permission_intent_recognizes_exact_name() -> None:
    assert github_intent(_REQUEST)
    assert not github_intent(_REQUEST + " локально")
