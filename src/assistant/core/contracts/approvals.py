from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from assistant.core.contracts.messages import ToolCall
from assistant.core.contracts.tasks import Task
from assistant.core.contracts.tools import RiskLevel


class Decision(BaseModel):
    approved: bool
    reason: str = ""

    @classmethod
    def approve(cls, reason: str = "") -> Decision:
        return cls(approved=True, reason=reason)

    @classmethod
    def deny(cls, reason: str = "") -> Decision:
        return cls(approved=False, reason=reason)


class ApprovalHandler(Protocol):
    async def request(self, task: Task, call: ToolCall, risk: RiskLevel) -> Decision: ...
