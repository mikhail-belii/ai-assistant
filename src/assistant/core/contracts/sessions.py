from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from assistant.core.contracts.messages import Message


class SessionStore(Protocol):
    async def load(self, session_id: str) -> list[Message]: ...

    async def append(self, session_id: str, messages: Sequence[Message]) -> None: ...

    async def clear(self, session_id: str) -> None: ...
