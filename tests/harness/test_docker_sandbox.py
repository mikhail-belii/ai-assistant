import asyncio
import shutil
import sys
from pathlib import Path

import pytest

from assistant.core.contracts import ToolError
from assistant.harness import DockerSandbox
from assistant.harness.docker_sandbox import mount_source
from assistant.harness.sandbox_settings import load_image


class _FakeProcess:
    def __init__(
        self,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int = 0,
        delay: float = 0.0,
    ) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self._returncode = returncode
        self._delay = delay

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._stdout, self._stderr

    @property
    def returncode(self) -> int:
        return self._returncode

    def terminate(self) -> None:
        self._returncode = -15

    async def wait(self) -> None:
        return None


class _ExecRecorder:
    def __init__(self, results: list[_FakeProcess]) -> None:
        self.calls: list[tuple[object, ...]] = []
        self._results = list(results)

    async def __call__(self, *args: object, **kwargs: object) -> _FakeProcess:
        self.calls.append(args)
        if self._results:
            return self._results.pop(0)
        return _FakeProcess()


async def test_run_invokes_docker_with_isolation_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorder = _ExecRecorder([_FakeProcess(stdout=b"ok")])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", recorder)

    await DockerSandbox(tmp_path, image="img").run("echo hi")

    argv = recorder.calls[0]
    assert argv[:2] == ("docker", "run")
    assert "--network" in argv and "none" in argv
    assert "--read-only" in argv
    assert "--cap-drop" in argv and "ALL" in argv
    assert "--security-opt" in argv and "no-new-privileges" in argv
    assert "-w" in argv and "/work" in argv
    assert argv[-4:] == ("img", "sh", "-c", "echo hi")


async def test_mount_maps_workdir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recorder = _ExecRecorder([_FakeProcess()])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", recorder)

    await DockerSandbox(tmp_path).run("echo")

    argv = recorder.calls[0]
    index = argv.index("-v")
    assert argv[index + 1] == f"{mount_source(tmp_path)}:/work"


def test_mount_source_windows_path() -> None:
    if sys.platform != "win32":
        pytest.skip("конвертация пути актуальна только на Windows")
    assert mount_source(Path("C:/Users/foo/proj")) == "/c/Users/foo/proj"


async def test_run_returns_result(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recorder = _ExecRecorder([_FakeProcess(stdout=b"hello", returncode=0)])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", recorder)

    result = await DockerSandbox(tmp_path).run("echo hi")

    assert result.exit_code == 0
    assert "hello" in result.stdout
    assert not result.timed_out
    assert recorder.calls[0][0] == "docker"


async def test_run_maps_exit_code_and_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorder = _ExecRecorder([_FakeProcess(stderr=b"boom", returncode=3)])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", recorder)

    result = await DockerSandbox(tmp_path).run("false")

    assert result.exit_code == 3
    assert "boom" in result.stderr


async def test_timeout_kills_container(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recorder = _ExecRecorder([_FakeProcess(delay=10.0), _FakeProcess()])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", recorder)

    result = await DockerSandbox(tmp_path).run("sleep 100", timeout_s=0.1)

    assert result.timed_out
    assert result.exit_code is None
    kill = recorder.calls[1]
    assert kill[0] == "docker"
    assert kill[1] == "kill"
    assert str(kill[2]).startswith("assistant-sandbox-")


async def test_missing_docker_is_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def raise_not_found(*args: object, **kwargs: object) -> _FakeProcess:
        raise FileNotFoundError

    monkeypatch.setattr(asyncio, "create_subprocess_exec", raise_not_found)

    with pytest.raises(ToolError, match="Docker не найден"):
        await DockerSandbox(tmp_path).run("ls")


async def test_run_uses_custom_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recorder = _ExecRecorder([_FakeProcess()])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", recorder)

    await DockerSandbox(tmp_path, network="bridge").run("echo")

    assert "--network" in recorder.calls[0] and "bridge" in recorder.calls[0]


def test_image_set_persists(tmp_path: Path) -> None:
    settings_path = tmp_path / "sandbox.json"
    sandbox = DockerSandbox(tmp_path, settings_path=settings_path)

    sandbox.image = "node:22"

    assert load_image(settings_path) == "node:22"


@pytest.mark.docker
async def test_real_docker_runs_echo(tmp_path: Path) -> None:
    if shutil.which("docker") is None:
        pytest.skip("docker не установлен")

    result = await DockerSandbox(tmp_path).run("echo hello-from-docker")

    assert result.exit_code == 0
    assert "hello-from-docker" in result.stdout
