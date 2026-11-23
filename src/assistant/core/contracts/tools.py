from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from assistant.core.contracts.context import MemoryStore
from assistant.core.contracts.sandbox import Sandbox
from assistant.core.contracts.tasks import Task


class RiskLevel(StrEnum):
    SAFE = "safe"
    WRITE = "write"
    DANGEROUS = "dangerous"

    @property
    def rank(self) -> int:
        return _RISK_RANK[self]

    def at_least(self, other: RiskLevel) -> bool:
        return self.rank >= other.rank


_RISK_RANK = {RiskLevel.SAFE: 0, RiskLevel.WRITE: 1, RiskLevel.DANGEROUS: 2}


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class ToolResult(BaseModel):
    content: str
    is_error: bool = False

    @classmethod
    def ok(cls, content: str) -> ToolResult:
        return cls(content=content)

    @classmethod
    def error(cls, content: str) -> ToolResult:
        return cls(content=content, is_error=True)


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class ToolContext:
    task: Task
    workdir: Path
    sandbox: Sandbox | None = None
    memory_store: MemoryStore | None = None

    def require_sandbox(self) -> Sandbox:
        if self.sandbox is None:
            raise ToolError("Песочница для выполнения команд не настроена")
        return self.sandbox


class Tool[ArgsT: BaseModel](ABC):
    name: str
    description: str
    risk: RiskLevel = RiskLevel.SAFE
    args_model: type[ArgsT]

    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)

    @abstractmethod
    async def run(self, args: ArgsT, ctx: ToolContext) -> ToolResult: ...


class ToolProvider(Protocol):
    async def list_tools(self) -> Sequence[Tool[Any]]: ...
