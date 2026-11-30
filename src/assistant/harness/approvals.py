from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from assistant.core.contracts import ApprovalHandler, Decision, RiskLevel, Task, ToolCall
from assistant.harness.policy import PolicySet


class AutoApprove:
    async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
        return Decision.approve("одобрено автоматически")


class AutoDeny:
    def __init__(self, reason: str = "подтвердить действие некому") -> None:
        self._reason = reason

    async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
        return Decision.deny(self._reason)


@dataclass(frozen=True)
class Verdict:
    kind: Literal["allow", "deny", "ask"]
    reason: str = ""


class ApprovalGate:
    def __init__(
        self,
        policies: PolicySet | None = None,
        owner_handler: ApprovalHandler | None = None,
        autonomous_handler: ApprovalHandler | None = None,
    ) -> None:
        self._policies = policies or PolicySet()
        self._owner_handler: ApprovalHandler = owner_handler or AutoDeny()
        self._autonomous_handler: ApprovalHandler = autonomous_handler or AutoDeny(
            "в автономном режиме опасные действия запрещены"
        )

    def evaluate(
        self, task: Task, call: ToolCall, risk: RiskLevel | None, *, require_approval: bool = False
    ) -> Verdict:
        policy = self._policies.for_task(task)
        if not policy.is_tool_permitted(call.name):
            return Verdict("deny", f"инструмент '{call.name}' запрещён политикой для этой задачи")
        if risk is not None and (require_approval or policy.needs_approval(risk)):
            return Verdict("ask")
        return Verdict("allow")

    async def ask(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision:
        handler = self._owner_handler if task.source == "owner" else self._autonomous_handler
        return await handler.request(task, call, risk)
