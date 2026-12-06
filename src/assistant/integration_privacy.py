from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic

from assistant.core.contracts import Message

_LIFETIME = 15 * 60
_TURNS = 3

type IntegrationModel = tuple[str, str, str]


def explicit_question(text: str, command: str) -> str | None:
    parts = text.strip().split(maxsplit=2)
    if len(parts) == 3 and parts[0].split("@", 1)[0].lower() == command:
        if parts[1].lower() == "ask":
            return parts[2]
    return None


@dataclass
class PrivateHistory:
    model: IntegrationModel
    turns: list[list[Message]] = field(default_factory=list[list[Message]])
    expires_at: float = 0

    @property
    def expired(self) -> bool:
        return monotonic() >= self.expires_at

    def messages(self) -> list[Message]:
        return [message for turn in self.turns for message in turn]

    def append(self, messages: list[Message]) -> None:
        self.turns = [*self.turns[-(_TURNS - 1) :], messages]
        self.expires_at = monotonic() + _LIFETIME
