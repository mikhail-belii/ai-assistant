from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Protocol

from opentelemetry import trace
from pydantic import BaseModel, Field

from assistant.core.contracts import GenerationSettings, LLMClient, Message, Usage
from assistant.observability.attributes import (
    llm_span_attributes,
    provider_from_base_url,
    usage_attributes,
)
from assistant.observability.context import bind_call_purpose

SUMMARY_SYSTEM_PROMPT = (
    "Ты помогаешь ИИ-агенту экономить контекст. Тебе дают предыдущую сводку (если она есть) "
    "и новую часть журнала работы агента. Составь обновлённую сводку, которая заменит "
    "весь этот журнал.\n"
    "Обязательно сохрани:\n"
    "- цели и требования владельца, его предпочтения и ограничения;\n"
    "- ключевые факты: пути файлов, имена, команды, числа, найденные значения, решения;\n"
    "- что уже сделано и с каким результатом;\n"
    "- ошибки и отказы: какие действия владелец отклонил (их нельзя повторять);\n"
    "- что ещё осталось сделать.\n"
    "Не выдумывай ничего, чего нет в журнале. Не пересказывай содержимое файлов целиком — "
    "только то, что важно для дальнейшей работы. Пиши по-русски, списком, "
    "не длиннее {max_words} слов. Выведи только сводку, без вступлений."
)


class SummaryResult(BaseModel):
    text: str
    usage: Usage = Field(default_factory=Usage)
    # Поле с дефолтом: старые реализации Summarizer остаются совместимыми.
    model: str = ""


class Summarizer(Protocol):
    async def summarize(self, previous: str, messages: Sequence[Message]) -> SummaryResult: ...


class LLMSummarizer:
    def __init__(
        self,
        client: LLMClient,
        settings: GenerationSettings,
        max_words: int = 350,
        max_result_chars: int = 1500,
        base_url: str = "",
    ) -> None:
        self._client = client
        self._settings = settings
        self._base_url = base_url
        self._max_words = max_words
        self._max_result_chars = max_result_chars

    async def summarize(self, previous: str, messages: Sequence[Message]) -> SummaryResult:
        parts: list[str] = []
        if previous.strip():
            parts.append(f"Предыдущая сводка:\n{previous.strip()}")
        parts.append("Новая часть журнала:\n" + render_transcript(messages, self._max_result_chars))
        request = [
            Message.system(SUMMARY_SYSTEM_PROMPT.format(max_words=self._max_words)),
            Message.user("\n\n".join(parts)),
        ]
        tracer = trace.get_tracer(__name__)
        attrs = llm_span_attributes(
            model=self._settings.model,
            provider=provider_from_base_url(self._base_url),
            purpose="summary",
        )
        with (
            bind_call_purpose("summary"),
            tracer.start_as_current_span("llm.generate", attributes=attrs) as span,
        ):
            response = await self._client.complete(request, [], self._settings)
            span.set_attributes(usage_attributes(response.usage))
            span.set_attribute("gen_ai.response.model", response.model)
            model = response.model or self._settings.model
        return SummaryResult(
            text=response.message.content.strip(), usage=response.usage, model=model
        )


def render_transcript(messages: Sequence[Message], max_result_chars: int = 1500) -> str:
    tool_names: dict[str, str] = {}
    lines: list[str] = []
    for message in messages:
        match message.role:
            case "user":
                lines.append(f"Владелец: {message.content}")
            case "assistant":
                if message.content.strip():
                    lines.append(f"Агент: {message.content}")
                for call in message.tool_calls:
                    tool_names[call.id] = call.name
                    args = json.dumps(call.arguments, ensure_ascii=False)
                    lines.append(f"Агент вызвал {call.name}({args})")
            case "tool":
                name = tool_names.get(message.tool_call_id or "", "инструмент")
                content = message.content
                if len(content) > max_result_chars:
                    hidden = len(content) - max_result_chars
                    content = f"{content[:max_result_chars]}… [ещё {hidden} символов]"
                lines.append(f"Результат {name}: {content}")
            case "system":
                pass
    return "\n".join(lines)
