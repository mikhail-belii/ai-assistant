from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

from assistant.core.contracts import CommandResult

_IS_WINDOWS = sys.platform == "win32"
_CHILD_ENV_OVERRIDES = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


class LocalSandbox:
    def __init__(
        self,
        workdir: Path,
        default_timeout_s: float = 60.0,
        max_output_chars: int = 20_000,
    ) -> None:
        self._workdir = workdir.resolve()
        self._default_timeout_s = default_timeout_s
        self._max_output_chars = max_output_chars

    @property
    def workdir(self) -> Path:
        return self._workdir

    async def run(self, command: str, timeout_s: float | None = None) -> CommandResult:
        timeout = timeout_s or self._default_timeout_s
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper() != "ASSISTANT_GITHUB_TOKEN"
        }
        env.update(_CHILD_ENV_OVERRIDES)
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=self._workdir,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=not _IS_WINDOWS,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except TimeoutError:
            await _kill_tree(process)
            return CommandResult(
                command=command, exit_code=None, stdout="", stderr="", timed_out=True
            )

        out, out_cut = self._clip(_decode(stdout))
        err, err_cut = self._clip(_decode(stderr))
        return CommandResult(
            command=command,
            exit_code=process.returncode,
            stdout=out,
            stderr=err,
            truncated=out_cut or err_cut,
        )

    def _clip(self, text: str) -> tuple[str, bool]:
        if len(text) <= self._max_output_chars:
            return text, False
        return text[: self._max_output_chars], True


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("oem" if _IS_WINDOWS else "utf-8", errors="replace")


async def _kill_tree(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    if sys.platform == "win32":
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/F",
            "/T",
            "/PID",
            str(process.pid),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await process.wait()
