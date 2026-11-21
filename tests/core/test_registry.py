import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from assistant.core.contracts import (
    RiskLevel,
    Task,
    Tool,
    ToolContext,
    ToolError,
    ToolResult,
    ToolSpec,
)
from assistant.core.tools import DuplicateToolError, StaticToolProvider, ToolRegistry
from assistant.testing import EchoTool, call


class SleepArgs(BaseModel):
    seconds: float


class SleepTool(Tool[SleepArgs]):
    name = "sleep"
    description = "Подождать."
    args_model = SleepArgs

    async def run(self, args: SleepArgs, ctx: ToolContext) -> ToolResult:
        await asyncio.sleep(args.seconds)
        return ToolResult.ok("проснулся")


class BoomArgs(BaseModel):
    pass


class BoomTool(Tool[BoomArgs]):
    name = "boom"
    description = "Всегда падает."
    args_model = BoomArgs

    async def run(self, args: BoomArgs, ctx: ToolContext) -> ToolResult:
        raise RuntimeError("всё сломалось")


class LoudTool(Tool[BoomArgs]):
    name = "loud"
    description = "Возвращает очень длинный текст."
    args_model = BoomArgs

    async def run(self, args: BoomArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult.ok("x" * 500)


CTX = ToolContext(task=Task(text="t"), workdir=Path("."))


def test_spec_is_generated_from_args_model() -> None:
    spec = EchoTool().spec()

    assert spec.name == "echo"
    assert spec.parameters["type"] == "object"
    assert spec.parameters["properties"]["text"]["type"] == "string"
    assert "title" not in spec.parameters


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(DuplicateToolError):
        ToolRegistry([EchoTool(), EchoTool()])


async def test_from_providers_collects_all_tools() -> None:
    registry = await ToolRegistry.from_providers(
        [StaticToolProvider([EchoTool()]), StaticToolProvider([BoomTool()])]
    )

    assert registry.names == ["echo", "boom"]


async def test_exception_in_tool_becomes_error_result() -> None:
    result = await ToolRegistry([BoomTool()]).execute(call("boom"), CTX)

    assert result.is_error
    assert "RuntimeError" in result.content
    assert "всё сломалось" in result.content


async def test_slow_tool_is_stopped_by_timeout() -> None:
    registry = ToolRegistry([SleepTool()], timeout_s=0.05)

    result = await registry.execute(call("sleep", seconds=5), CTX)

    assert result.is_error
    assert "не уложился" in result.content


async def test_long_output_is_truncated() -> None:
    registry = ToolRegistry([LoudTool()], max_output_chars=100)

    result = await registry.execute(call("loud"), CTX)

    assert result.content.startswith("x" * 100)
    assert "скрыто ещё 400 символов" in result.content


class RefusingTool(Tool[BoomArgs]):
    name = "refuse"
    description = "Ожидаемо отказывает."
    args_model = BoomArgs

    async def run(self, args: BoomArgs, ctx: ToolContext) -> ToolResult:
        raise ToolError("Файл не найден")


async def test_tool_error_message_is_passed_as_is() -> None:
    result = await ToolRegistry([RefusingTool()]).execute(call("refuse"), CTX)

    assert result.is_error
    assert result.content == "Файл не найден"


class FreeArgs(BaseModel):
    model_config = ConfigDict(extra="allow")


class DynamicTool(Tool[FreeArgs]):
    args_model = FreeArgs

    def __init__(self, name: str, schema: dict[str, Any], risk: RiskLevel) -> None:
        self.name = name
        self.description = f"Динамический инструмент {name}"
        self.risk = risk
        self._schema = schema

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self._schema)

    async def run(self, args: FreeArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(str(args.model_dump()))


async def test_tools_can_be_created_dynamically() -> None:
    schema = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}
    registry = ToolRegistry(
        [
            DynamicTool("search", schema, RiskLevel.SAFE),
            DynamicTool("deploy", {}, RiskLevel.DANGEROUS),
        ]
    )

    result = await registry.execute(call("search", q="агенты"), CTX)

    assert registry.names == ["search", "deploy"]
    assert registry.specs()[0].parameters == schema
    assert result.content == "{'q': 'агенты'}"
    deploy = registry.get("deploy")
    assert deploy is not None
    assert deploy.risk == RiskLevel.DANGEROUS
