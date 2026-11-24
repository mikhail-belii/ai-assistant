from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from assistant.core.contracts.tasks import Task


class ContextContributor(Protocol):
    async def contribute(self, task: Task) -> str | None: ...


class SkillMeta(BaseModel):
    name: str
    description: str


class SkillCatalog(Protocol):
    def list_skills(self) -> list[SkillMeta]: ...

    def load(self, name: str) -> str: ...


class MemoryItem(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    text: str
    # Как применять факт. Хранится в метаданных и не участвует в embedding,
    # чтобы служебные указания не размывали вектор факта.
    instruction: str | None = None
    tags: list[str] = Field(default_factory=list[str])
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    session_id: str | None = None
    task_text: str | None = None
    category: str = "general"
    score: float = 1.0


class MemoryStore(Protocol):
    async def recall(self, query: str, limit: int = 5) -> list[MemoryItem]: ...

    async def remember(self, item: MemoryItem) -> None: ...

    async def forget_by_query(self, query: str, limit: int = 10) -> int: ...

    async def clear_all(self) -> int: ...
