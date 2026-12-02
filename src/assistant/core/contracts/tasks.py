from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

TaskSource = Literal["owner", "autonomous"]


class Budget(BaseModel):
    max_steps: int = 20
    max_total_tokens: int | None = None


class Task(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    text: str
    source: TaskSource = "owner"
    session_id: str = "default"
    budget: Budget = Field(default_factory=Budget)
    model: str | None = None
    # Канал, из которого пришла задача; добавлено с дефолтом для обратной совместимости.
    interface: str = "cli"
    private_calendar: bool = False
