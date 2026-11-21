from __future__ import annotations

import asyncio
import time

from pydantic import BaseModel

from assistant.core.contracts import GenerationSettings, LLMClient, Message, ToolSpec
from assistant.core.models.profiles import ModelProfile

_PING_TOOL = ToolSpec(
    name="ping",
    description="Проверочный инструмент. Вызови его, когда просят.",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)


class ValidationReport(BaseModel):
    ok: bool
    message: str
    latency_ms: int | None = None


async def check_profile(
    client: LLMClient, profile: ModelProfile, timeout_s: float = 90.0
) -> ValidationReport:
    messages = [
        Message.system("Ты проверочный агент. Всегда вызывай инструменты, когда тебя просят."),
        Message.user("Вызови инструмент ping с аргументом text='ok'. Больше ничего не делай."),
    ]
    settings = GenerationSettings(model=profile.model, temperature=0)
    started = time.perf_counter()
    try:
        response = await asyncio.wait_for(
            client.complete(messages, [_PING_TOOL], settings), timeout=timeout_s
        )
    except TimeoutError:
        return ValidationReport(ok=False, message=f"Модель не ответила за {timeout_s:g} с")
    except Exception as e:
        return ValidationReport(ok=False, message=f"Запрос не удался: {e}")
    latency_ms = int((time.perf_counter() - started) * 1000)

    if not any(call.name == "ping" for call in response.message.tool_calls):
        return ValidationReport(
            ok=False,
            message=(
                "Модель ответила, но не вызвала инструмент. Скорее всего, она не поддерживает "
                "tool calling, а без этого агент работать не сможет."
            ),
            latency_ms=latency_ms,
        )
    return ValidationReport(
        ok=True,
        message=f"Модель доступна и умеет вызывать инструменты ({latency_ms} мс)",
        latency_ms=latency_ms,
    )
