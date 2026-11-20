from __future__ import annotations

from pydantic import BaseModel, Field

from assistant.core.contracts import RiskLevel, Task


class Policy(BaseModel):
    approval_required_from: RiskLevel | None = RiskLevel.DANGEROUS
    allowed_tools: frozenset[str] | None = None
    denied_tools: frozenset[str] = Field(default_factory=frozenset[str])

    def is_tool_permitted(self, name: str) -> bool:
        if name in self.denied_tools:
            return False
        return self.allowed_tools is None or name in self.allowed_tools

    def needs_approval(self, risk: RiskLevel) -> bool:
        threshold = self.approval_required_from
        return threshold is not None and risk.at_least(threshold)


class PolicySet(BaseModel):
    owner: Policy = Field(default_factory=Policy)
    autonomous: Policy = Field(default_factory=Policy)

    def for_task(self, task: Task) -> Policy:
        return self.owner if task.source == "owner" else self.autonomous
