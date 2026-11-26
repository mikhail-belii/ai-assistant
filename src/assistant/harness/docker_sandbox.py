from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from uuid import uuid4

from assistant.core.contracts import CommandResult, ToolError
from assistant.harness.sandbox_settings import save_image

_IS_WINDOWS = sys.platform == "win32"
_CONTAINER_WORKDIR = "/work"
_CHILD_ENV_OVERRIDES = (("PYTHONUTF8", "1"), ("PYTHONIOENCODING", "utf-8"))


def mount_source(path: Path) -> str:
    resolved = str(path.resolve())
    if _IS_WINDOWS:
        resolved = resolved.replace("\\", "/")
        if len(resolved) >= 2 and resolved[1] == ":":
            resolved = "/" + resolved[0].lower() + resolved[2:]
    return resolved


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


class DockerSandbox:
    def __init__(
        self,
        workdir: Path,
        image: str = "python:3.12-slim",
        default_timeout_s: float = 120.0,
        max_output_chars: int = 20_000,
        user: str = "1000:1000",
        memory: str = "512m",
        cpus: str = "1.0",
        pids_limit: int = 128,
        network: str = "none",
        settings_path: Path | None = None,
    ) -> None:
        self._workdir = workdir.resolve()
        self._image = image
        self._default_timeout_s = default_timeout_s
        self._max_output_chars = max_output_chars
        self._user = user
        self._memory = memory
        self._cpus = cpus
        self._pids_limit = pids_limit
        self._network = network
        self._settings_path = settings_path

    @property
    def workdir(self) -> Path:
        return self._workdir

    @property
    def image(self) -> str:
        return self._image

    @image.setter
    def image(self, value: str) -> None:
        self._image = value
        if self._settings_path is not None:
            save_image(self._settings_path, value)

    def _build_args(self, name: str, command: str) -> list[str]:
        mount = f"{mount_source(self._workdir)}:{_CONTAINER_WORKDIR}"
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            self._network,
            "--user",
            self._user,
            "--memory",
            self._memory,
            "--cpus",
            self._cpus,
            "--pids-limit",
            str(self._pids_limit),
            "--read-only",
            "--tmpfs",
            "/tmp",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-v",
            mount,
            "-w",
            _CONTAINER_WORKDIR,
        ]
        for key, value in _CHILD_ENV_OVERRIDES:
            args += ["-e", f"{key}={value}"]
        args += [self._image, "sh", "-c", command]
        return args

    async def run(self, command: str, timeout_s: float | None = None) -> CommandResult:
        timeout = timeout_s or self._default_timeout_s
        name = f"assistant-sandbox-{uuid4().hex[:12]}"
        try:
            process = await asyncio.create_subprocess_exec(
                *self._build_args(name, command),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise ToolError(
                "Docker не найден: установите Docker и убедитесь, что команда "
                "'docker' доступна в PATH"
            ) from exc

        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except TimeoutError:
            await _stop_container(name, process)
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


async def _stop_container(name: str, process: asyncio.subprocess.Process) -> None:
    try:
        killer = await asyncio.create_subprocess_exec(
            "docker",
            "kill",
            name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    except (FileNotFoundError, OSError):
        pass
    if process.returncode is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    try:
        await process.wait()
    except ProcessLookupError:
        pass
