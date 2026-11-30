from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from assistant.core.contracts import (
    Tool,
    ToolCall,
    ToolContext,
    ToolError,
    ToolProvider,
    ToolResult,
    ToolSpec,
)


class DuplicateToolError(ValueError):
    pass


class StaticToolProvider:
    def __init__(self, tools: Iterable[Tool[Any]]) -> None:
        self._tools = list(tools)

    async def list_tools(self) -> Sequence[Tool[Any]]:
        return self._tools


class ToolRegistry:
    def __init__(
        self,
        tools: Iterable[Tool[Any]] = (),
        timeout_s: float = 60.0,
        max_output_chars: int = 20_000,
    ) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        self._timeout_s = timeout_s
        self._max_output_chars = max_output_chars
        for tool in tools:
            self.register(tool)

    @classmethod
    async def from_providers(
        cls,
        providers: Iterable[ToolProvider],
        timeout_s: float = 60.0,
        max_output_chars: int = 20_000,
    ) -> ToolRegistry:
        registry = cls(timeout_s=timeout_s, max_output_chars=max_output_chars)
        for provider in providers:
            for tool in await provider.list_tools():
                registry.register(tool)
        return registry

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise DuplicateToolError(f"Инструмент '{tool.name}' уже зарегистрирован")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [tool.spec() for tool in self._tools.values()]

    def validate_arguments(self, call: ToolCall) -> BaseModel | ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(self._tools) or "нет"
            return ToolResult.error(
                f"Инструмент '{call.name}' не существует. Доступные инструменты: {available}"
            )

        if call.invalid_arguments is not None:
            return ToolResult.error(
                f"Аргументы вызова не являются корректным JSON-объектом: {call.invalid_arguments}"
            )

        try:
            return tool.args_model.model_validate(call.arguments)
        except ValidationError as e:
            return ToolResult.error(f"Некорректные аргументы для '{call.name}': {_short(e)}")

    async def execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        args = self.validate_arguments(call)
        if isinstance(args, ToolResult):
            return args
        tool = self._tools[call.name]
        try:
            result = await asyncio.wait_for(tool.run(args, ctx), timeout=self._timeout_s)
        except TimeoutError:
            return ToolResult.error(
                f"Инструмент '{call.name}' не уложился в {self._timeout_s:g} с и был остановлен"
            )
        except ToolError as e:
            return ToolResult.error(str(e))
        except Exception as e:
            return ToolResult.error(f"Инструмент '{call.name}' упал: {type(e).__name__}: {e}")

        return self._truncate(result)

    def _truncate(self, result: ToolResult) -> ToolResult:
        if len(result.content) <= self._max_output_chars:
            return result
        cut = result.content[: self._max_output_chars]
        hidden = len(result.content) - self._max_output_chars
        return result.model_copy(
            update={"content": f"{cut}\n\n[вывод обрезан: скрыто ещё {hidden} символов]"}
        )


def _short(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors():
        location = ".".join(str(p) for p in item["loc"]) or "аргументы"
        parts.append(f"{location}: {item['msg']}")
    return "; ".join(parts)
