from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from assistant.core.context.summarizer import Summarizer
from assistant.core.context.tokens import TokenCounter, estimate_tokens
from assistant.core.contracts import ContextContributor, Message, Task, Usage

logger = logging.getLogger(__name__)

COMPACTED_MARKER = "[результат сокращён для экономии контекста"
SUMMARY_HEADING = "## Сводка предыдущей работы"
SUMMARY_INTRO = (
    "Ранняя часть разговора и уже выполненные шаги заменены этой сводкой. "
    "Опирайся на неё; если нужны точные данные, получи их инструментами заново."
)

CompactionMethod = Literal["summary", "truncate"]


class ContextLimits(BaseModel):
    compact_after_tokens: int | None = None
    max_tokens: int | None = None
    keep_recent_steps: int = 2
    preview_chars: int = 300


@dataclass
class SummaryState:
    text: str = ""
    covered: int = 1

    @property
    def active(self) -> bool:
        return bool(self.text) and self.covered > 1


@dataclass(frozen=True)
class PreparedContext:
    messages: list[Message]
    tokens_before: int
    tokens_after: int
    raw_tokens: int
    compacted_results: int = 0
    dropped_messages: int = 0
    summarized_messages: int = 0
    method: CompactionMethod | None = None
    summary_usage: Usage = field(default_factory=Usage)
    summary_model: str = ""

    @property
    def changed(self) -> bool:
        return self.method is not None or self.dropped_messages > 0


@dataclass(frozen=True)
class _CachedSummary:
    covered_count: int
    fingerprint: str
    text: str


class ContextManager:
    def __init__(
        self,
        contributors: Iterable[ContextContributor] = (),
        limits: ContextLimits | None = None,
        counter: TokenCounter | None = None,
        *,
        memory_contributors: Iterable[ContextContributor] = (),
    ) -> None:
        self._contributors = list(contributors)
        self._memory_contributors = list(memory_contributors)
        self._limits = limits or ContextLimits()
        self._counter = counter or TokenCounter()
        self._session_summaries: dict[str, _CachedSummary] = {}

    @property
    def limits(self) -> ContextLimits:
        return self._limits

    @property
    def counter(self) -> TokenCounter:
        return self._counter

    def add_contributor(self, contributor: ContextContributor) -> None:
        self._contributors.append(contributor)

    def add_memory_contributor(self, contributor: ContextContributor) -> None:
        """Добавить источник динамической памяти, отдельный от системного промпта."""
        self._memory_contributors.append(contributor)

    async def build_system_prompt(self, base: str, task: Task) -> str:
        sections = [base.strip()]
        for contributor in self._contributors:
            section = await self._contribute(contributor, task)
            if section:
                sections.append(section)
        return "\n\n".join(sections)

    async def build_memory_context(self, task: Task) -> str:
        """Собрать найденные воспоминания в отдельный блок для задачи."""
        sections: list[str] = []
        for contributor in self._memory_contributors:
            section = await self._contribute(contributor, task)
            if section:
                sections.append(section)
        return "\n\n".join(sections)

    async def _contribute(self, contributor: ContextContributor, task: Task) -> str | None:
        try:
            section = await contributor.contribute(task)
        except Exception:
            logger.exception(
                "Источник контекста %s упал, раздел пропущен", type(contributor).__name__
            )
            return None
        return section.strip() if section and section.strip() else None

    def initial_state(self, session_id: str, history: Sequence[Message]) -> SummaryState:
        cached = self._session_summaries.get(session_id)
        if cached is None or cached.covered_count > len(history):
            return SummaryState()
        if _fingerprint(history[: cached.covered_count]) != cached.fingerprint:
            return SummaryState()
        return SummaryState(text=cached.text, covered=cached.covered_count + 1)

    def remember(self, session_id: str, state: SummaryState, messages: Sequence[Message]) -> None:
        if not state.active:
            return
        covered = messages[1 : state.covered]
        self._session_summaries[session_id] = _CachedSummary(
            covered_count=len(covered), fingerprint=_fingerprint(covered), text=state.text
        )

    def forget(self, session_id: str) -> None:
        self._session_summaries.pop(session_id, None)

    async def prepare(
        self,
        messages: Sequence[Message],
        history_end: int,
        *,
        limits: ContextLimits | None = None,
        model: str = "",
        overhead: int = 0,
        state: SummaryState | None = None,
        summarizer: Summarizer | None = None,
    ) -> PreparedContext:
        limits = limits or self._limits
        state = state or SummaryState()

        def count(view: Sequence[Message]) -> int:
            return self._counter.estimate(view, model, overhead)

        view, view_history_end = build_view(messages, history_end, state)
        before = count(view)
        method: CompactionMethod | None = None
        summarized = compacted = dropped = 0
        summary_usage = Usage()
        summary_model = ""

        over_soft = limits.compact_after_tokens is not None and before > limits.compact_after_tokens
        if over_soft and summarizer is not None:
            cut = summary_cut(messages, history_end, limits.keep_recent_steps)
            if cut > state.covered:
                start = state.covered
                try:
                    result = await summarizer.summarize(state.text, messages[start:cut])
                except Exception:
                    logger.exception("Не удалось пересказать историю, применяю обрезку")
                else:
                    summary_usage = result.usage
                    summary_model = result.model
                    if result.text:
                        state.text, state.covered = result.text, cut
                        summarized = cut - start
                        method = "summary"
                        view, view_history_end = build_view(messages, history_end, state)
                    else:
                        logger.warning("Модель вернула пустую сводку, применяю обрезку")

        if (
            limits.compact_after_tokens is not None
            and count(view) > limits.compact_after_tokens
            and (method is None or over_hard(count(view), limits))
        ):
            view, compacted = compact_tool_results(view, limits)
            if compacted and method is None:
                method = "truncate"

        if limits.max_tokens is not None and count(view) > limits.max_tokens:
            view, dropped = drop_old_turns(view, view_history_end, limits.max_tokens, count)
            if count(view) > limits.max_tokens:
                tight = limits.model_copy(update={"keep_recent_steps": 1})
                view, extra = compact_tool_results(view, tight)
                compacted += extra
                if extra and method is None:
                    method = "truncate"

        return PreparedContext(
            messages=view,
            tokens_before=before,
            tokens_after=count(view),
            raw_tokens=self._counter.raw(view, overhead),
            compacted_results=compacted,
            dropped_messages=dropped,
            summarized_messages=summarized,
            method=method,
            summary_usage=summary_usage,
            summary_model=summary_model,
        )


def over_hard(tokens: int, limits: ContextLimits) -> bool:
    return limits.max_tokens is not None and tokens > limits.max_tokens


def build_view(
    messages: Sequence[Message], history_end: int, state: SummaryState
) -> tuple[list[Message], int]:
    if not state.active or not messages:
        return list(messages), history_end
    system = messages[0]
    summary = f"{SUMMARY_HEADING}\n{SUMMARY_INTRO}\n\n{state.text}"
    head = system.model_copy(update={"content": f"{system.content}\n\n{summary}"})
    if state.covered <= history_end:
        rest = list(messages[state.covered :])
        return [head, *rest], 1 + (history_end - state.covered)
    task = messages[history_end] if history_end < len(messages) else None
    rest = list(messages[state.covered :])
    if task is None:
        return [head, *rest], 1
    return [head, task, *rest], 1


def summary_cut(messages: Sequence[Message], history_end: int, keep_recent_steps: int) -> int:
    cut = history_end
    seen = 0
    for index in range(len(messages) - 1, history_end, -1):
        message = messages[index]
        if message.role == "assistant" and message.tool_calls:
            seen += 1
            if seen == keep_recent_steps:
                cut = index
                break
    while 1 < cut < len(messages) and messages[cut].role == "tool":
        cut -= 1
    return cut


def compact_tool_results(
    messages: Sequence[Message], limits: ContextLimits
) -> tuple[list[Message], int]:
    protected_from = _recent_steps_start(messages, limits.keep_recent_steps)
    preview = limits.preview_chars
    compacted = 0
    result: list[Message] = []
    for index, message in enumerate(messages):
        if (
            index < protected_from
            and message.role == "tool"
            and len(message.content) > preview * 2
            and COMPACTED_MARKER not in message.content
        ):
            short = (
                f"{message.content[:preview]}…\n{COMPACTED_MARKER}: "
                f"было {len(message.content)} символов. "
                "Если нужны подробности, вызови инструмент снова.]"
            )
            result.append(message.model_copy(update={"content": short}))
            compacted += 1
        else:
            result.append(message)
    return result, compacted


def drop_old_turns(
    messages: Sequence[Message],
    history_end: int,
    max_tokens: int,
    count: Callable[[Sequence[Message]], int] = estimate_tokens,
) -> tuple[list[Message], int]:
    result = list(messages)
    dropped = 0
    history_end = min(history_end, len(result))
    while count(result) > max_tokens:
        next_turn = _next_user_index(result, start=2, stop=history_end)
        if next_turn is None:
            if history_end > 1:
                dropped += history_end - 1
                del result[1:history_end]
                history_end = 1
            break
        removed = next_turn - 1
        del result[1:next_turn]
        dropped += removed
        history_end -= removed
    return result, dropped


def _fingerprint(messages: Sequence[Message]) -> str:
    digest = hashlib.sha256()
    for message in messages:
        digest.update(message.model_dump_json().encode("utf-8"))
    return digest.hexdigest()


def _recent_steps_start(messages: Sequence[Message], keep_recent_steps: int) -> int:
    if keep_recent_steps <= 0:
        return len(messages)
    seen = 0
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.role == "assistant" and message.tool_calls:
            seen += 1
            if seen == keep_recent_steps:
                return index
    return 0


def _next_user_index(messages: Sequence[Message], start: int, stop: int) -> int | None:
    for index in range(start, stop):
        if messages[index].role == "user":
            return index
    return None
