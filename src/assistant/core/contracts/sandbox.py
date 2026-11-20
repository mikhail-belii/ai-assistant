from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


class CommandResult(BaseModel):
    command: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False

    def render(self) -> str:
        parts = [f"$ {self.command}"]
        if self.timed_out:
            parts.append("[команда остановлена по таймауту]")
        else:
            parts.append(f"[код завершения: {self.exit_code}]")
        if self.stdout:
            parts.append(f"stdout:\n{self.stdout}")
        if self.stderr:
            parts.append(f"stderr:\n{self.stderr}")
        if not self.stdout and not self.stderr:
            parts.append("(вывода нет)")
        if self.truncated:
            parts.append("[вывод обрезан]")
        return "\n".join(parts)


class Sandbox(Protocol):
    @property
    def workdir(self) -> Path: ...

    async def run(self, command: str, timeout_s: float | None = None) -> CommandResult: ...
