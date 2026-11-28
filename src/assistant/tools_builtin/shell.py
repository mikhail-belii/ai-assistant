from __future__ import annotations

from pydantic import BaseModel, Field

from assistant.core.contracts import RiskLevel, Tool, ToolContext, ToolResult


class RunCommandArgs(BaseModel):
    command: str = Field(description="Команда для выполнения в корне проекта")
    timeout_s: float | None = Field(
        default=None,
        description="Таймаут в секундах; по умолчанию используется настройка песочницы",
    )


class RunCommandTool(Tool[RunCommandArgs]):
    name = "run_command"
    description = (
        "Выполнить команду оболочки в папке проекта и вернуть код завершения, stdout и stderr. "
        "Используй для запуска тестов, git и утилит. "
        "Для веб-поиска и чтения сайтов используй web_search и web_read. "
        "Каждый вызов требует подтверждения пользователя."
    )
    risk = RiskLevel.DANGEROUS
    args_model = RunCommandArgs

    async def run(self, args: RunCommandArgs, ctx: ToolContext) -> ToolResult:
        result = await ctx.require_sandbox().run(args.command, args.timeout_s)
        failed = result.timed_out or result.exit_code != 0
        return ToolResult(content=result.render(), is_error=failed)
