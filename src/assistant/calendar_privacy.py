from __future__ import annotations

import re
from collections.abc import Sequence

from assistant.core.contracts import Message
from assistant.integration_privacy import explicit_question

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


def explicit_calendar_question(text: str) -> str | None:
    return explicit_question(text, "/calendar")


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
