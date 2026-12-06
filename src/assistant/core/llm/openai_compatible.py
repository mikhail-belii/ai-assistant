from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any, cast

from openai import APIError, AsyncOpenAI, Omit, omit
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
)
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from assistant.core.contracts import (
    GenerationSettings,
    LLMError,
    LLMResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)
from assistant.observability.attributes import (
    llm_span_attributes,
    provider_from_base_url,
    usage_attributes,
)
from assistant.observability.config import get_config
from assistant.observability.context import (
    current_call_purpose,
    current_context,
    gateway_metadata,
)
from assistant.observability.cost import response_cost_usd
from assistant.observability.redaction import mask_secrets

logger = logging.getLogger(__name__)

_REASONING_FIELDS = ("reasoning", "reasoning_content")


def to_openai_message(message: Message) -> ChatCompletionMessageParam:
    match message.role:
        case "system":
            return {"role": "system", "content": message.content}
        case "user":
            return {"role": "user", "content": message.content}
        case "tool":
            return {
                "role": "tool",
                "content": message.content,
                "tool_call_id": message.tool_call_id or "",
            }
        case "assistant":
            result: ChatCompletionAssistantMessageParam = {
                "role": "assistant",
                "content": message.content,
            }
            if message.tool_calls:
                result["tool_calls"] = [_to_openai_tool_call(c) for c in message.tool_calls]
            return result


def _to_openai_tool_call(call: ToolCall) -> ChatCompletionMessageFunctionToolCallParam:
    arguments = call.invalid_arguments or json.dumps(call.arguments, ensure_ascii=False)
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": arguments},
    }


def to_openai_tool(spec: ToolSpec) -> ChatCompletionFunctionToolParam:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    }


def parse_arguments(raw: str | None) -> tuple[dict[str, Any], str | None]:
    if not raw or not raw.strip():
        return {}, None
    try:
        parsed: object = json.loads(raw)
    except json.JSONDecodeError:
        return {}, raw
    if not isinstance(parsed, dict):
        return {}, raw
    return cast(dict[str, Any], parsed), None


def from_openai_completion(completion: ChatCompletion) -> LLMResponse:
    if not completion.choices:
        raise LLMError("Модель вернула пустой ответ без choices")
    raw_message = completion.choices[0].message

    tool_calls: list[ToolCall] = []
    for raw_call in raw_message.tool_calls or []:
        if raw_call.type != "function":
            continue
        arguments, invalid = parse_arguments(raw_call.function.arguments)
        tool_calls.append(
            ToolCall(
                id=raw_call.id,
                name=raw_call.function.name,
                arguments=arguments,
                invalid_arguments=invalid,
            )
        )

    usage = Usage()
    if completion.usage is not None:
        details = completion.usage.prompt_tokens_details
        usage = Usage(
            input_tokens=completion.usage.prompt_tokens,
            output_tokens=completion.usage.completion_tokens,
            cached_tokens=(details.cached_tokens or 0) if details else 0,
        )

    return LLMResponse(
        message=Message.assistant(raw_message.content or "", tool_calls),
        usage=usage,
        model=completion.model,
        reasoning=_extract_reasoning(raw_message.model_extra),
    )


def _extract_reasoning(extra: dict[str, Any] | None) -> str | None:
    if not extra:
        return None
    for field in _REASONING_FIELDS:
        value = extra.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _or_omit[T](value: T | None) -> T | Omit:
    return omit if value is None else value


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._base_url = base_url
        self._client = client or AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout_s,
            max_retries=max_retries,
        )

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        settings: GenerationSettings,
    ) -> LLMResponse:
        provider = provider_from_base_url(self._base_url)
        purpose = current_call_purpose()
        attrs = llm_span_attributes(
            model=settings.model,
            provider=provider,
            purpose=purpose,
            base_url=self._base_url,
        )
        current = trace.get_current_span()
        owns_span = not current.is_recording()
        span = (
            trace.get_tracer(__name__).start_span("llm.generate", attributes=attrs)
            if owns_span
            else current
        )
        span.set_attributes(attrs)
        metadata = gateway_metadata()
        extra_body = {"metadata": metadata} if metadata else None
        private = current_context().private
        with trace.use_span(span, end_on_exit=owns_span, record_exception=not private):
            try:
                raw_response = await self._client.chat.completions.with_raw_response.create(
                    model=settings.model,
                    messages=[to_openai_message(m) for m in messages],
                    tools=[to_openai_tool(t) for t in tools] if tools else omit,
                    temperature=_or_omit(settings.temperature),
                    max_tokens=_or_omit(settings.max_output_tokens),
                    extra_body=extra_body,
                )
                completion = raw_response.parse()
                response = from_openai_completion(completion)
                cost = response_cost_usd(raw_response.headers)
                if cost:
                    response.usage = response.usage.model_copy(update={"cost_usd": cost})
            except APIError as e:
                span.set_status(Status(StatusCode.ERROR, type(e).__name__))
                span.set_attribute("error.type", type(e).__name__)
                logger.warning(
                    "LLM API завершился ошибкой %s после не более чем %s повторов",
                    type(e).__name__,
                    self._client.max_retries,
                )
                raise LLMError(f"Ошибка API модели: {e}") from e
            except LLMError as e:
                span.set_status(Status(StatusCode.ERROR, type(e).__name__))
                span.set_attribute("error.type", type(e).__name__)
                raise

            span.set_attributes(usage_attributes(response.usage))
            span.set_attribute("gen_ai.response.model", response.model)

            config = get_config()
            if config.capture_content and not private:
                span.set_attribute(
                    "input.value",
                    mask_secrets(
                        json.dumps([to_openai_message(m) for m in messages], ensure_ascii=False)
                    )[: config.capture_chars],
                )
                span.set_attribute(
                    "output.value",
                    mask_secrets(response.message.content)[: config.capture_chars],
                )
            return response
