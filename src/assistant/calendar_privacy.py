from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from time import monotonic

from assistant.core.contracts import Message

CALENDAR_TOOLS = frozenset(
    {
        "calendar_list_events",
        "calendar_find_free_time",
        "calendar_create_event",
        "calendar_cancel_event",
        "calendar_get_series",
    }
)
_INTENT = re.compile(
    r"\b(?:календар\w*|(?:мо[её]|покажи) расписани\w*|"
    r"(?:поставь|запланируй|добавь|создай|отмени)\b[^.!?\n]{0,80}\b(?:встреч\w*|событи\w*|сери\w*)|"
    r"(?:покажи|перечисли|какие у меня)\b[^.!?\n]{0,50}\b(?:встреч\w*|событи\w*)|"
    r"что (?:у меня )?(?:запланировано|назначено)|"
    r"свободн\w* (?:врем\w*|окн\w*|\d+)|когда я свобод\w*|"
    r"что у меня (?:на |после )?(?:сегодня|завтра|послезавтра|недел\w*))\b",
    re.IGNORECASE,
)
_FOLLOWUP = re.compile(
    r"^(?:(?:теперь|тогда)\s+)?(?:отмени\w*|запланируй\w*|а (?:сегодня|завтра|послезавтра))\b",
    re.I,
)
_REMINDER = re.compile(r"\b(?:напомни\w*|напоминани\w*)\b", re.I)
_LIFETIME = 15 * 60
_TURNS = 3


def explicit_calendar_question(text: str) -> str | None:
    parts = text.strip().split(maxsplit=2)
    if len(parts) == 3 and parts[0].split("@", 1)[0].lower() == "/calendar":
        if parts[1].lower() == "ask":
            return parts[2]
    return None


def calendar_intent(text: str, *, followup: bool) -> bool:
    return (
        not text.startswith("/")
        and not _REMINDER.search(text)
        and bool(_INTENT.search(text) or (followup and _FOLLOWUP.search(text)))
    )


def without_calendar_turns(messages: Sequence[Message]) -> list[Message]:
    """Исключить старые обращения к календарю из обычной загружаемой истории."""
    visible: list[Message] = []
    turn: list[Message] = []
    for message in messages:
        if message.role == "user" and turn:
            _append_regular_turn(visible, turn)
            turn = []
        turn.append(message)
    _append_regular_turn(visible, turn)
    return visible


def _append_regular_turn(visible: list[Message], turn: list[Message]) -> None:
    if not any(call.name in CALENDAR_TOOLS for message in turn for call in message.tool_calls):
        visible.extend(turn)


type CalendarModel = tuple[str, str, str]


@dataclass
class CalendarHistory:
    model: CalendarModel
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
