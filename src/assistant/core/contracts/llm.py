from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from assistant.core.contracts.messages import GenerationSettings, LLMResponse, Message
from assistant.core.contracts.tools import ToolSpec


class LLMError(Exception):
    pass


class LLMClient(Protocol):
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        settings: GenerationSettings,
    ) -> LLMResponse: ...
