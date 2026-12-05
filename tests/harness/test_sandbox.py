import sys
import time
from pathlib import Path

import pytest

from assistant.core.contracts import Task, ToolContext
from assistant.core.tools import ToolRegistry
from assistant.harness import LocalSandbox
from assistant.testing import call
from assistant.tools_builtin import RunCommandTool

PY = f'"{sys.executable}"'


async def test_runs_command_in_workdir(tmp_path: Path) -> None:
    (tmp_path / "marker.txt").write_text("", encoding="utf-8")
    sandbox = LocalSandbox(tmp_path)

    result = await sandbox.run(f"{PY} -c \"import os; print(sorted(os.listdir('.')))\"")

    assert result.exit_code == 0
    assert "marker.txt" in result.stdout
    assert not result.timed_out


async def test_reports_exit_code_and_stderr(tmp_path: Path) -> None:
    sandbox = LocalSandbox(tmp_path)

    result = await sandbox.run(f"{PY} -c \"import sys; sys.stderr.write('плохо'); sys.exit(3)\"")

    assert result.exit_code == 3
    assert "плохо" in result.stderr


async def test_timeout_kills_process(tmp_path: Path) -> None:
    sandbox = LocalSandbox(tmp_path)
    started = time.monotonic()

    result = await sandbox.run(f'{PY} -c "import time; time.sleep(30)"', timeout_s=0.5)

    assert result.timed_out
    assert result.exit_code is None
    assert time.monotonic() - started < 10


async def test_output_is_clipped(tmp_path: Path) -> None:
    sandbox = LocalSandbox(tmp_path, max_output_chars=50)

    result = await sandbox.run(f"{PY} -c \"print('x' * 500)\"")

    assert len(result.stdout) == 50
    assert result.truncated


async def test_run_command_tool_uses_sandbox(tmp_path: Path) -> None:
    ctx = ToolContext(task=Task(text="t"), workdir=tmp_path, sandbox=LocalSandbox(tmp_path))
    registry = ToolRegistry([RunCommandTool()])

    ok = await registry.execute(call("run_command", command=f'{PY} -c "print(42)"'), ctx)
    failed = await registry.execute(call("run_command", command=f'{PY} -c "exit(1)"'), ctx)

    assert "42" in ok.content
    assert "[код завершения: 0]" in ok.content
    assert not ok.is_error
    assert failed.is_error


async def test_run_command_without_sandbox_is_a_clear_error(tmp_path: Path) -> None:
    ctx = ToolContext(task=Task(text="t"), workdir=tmp_path)

    result = await ToolRegistry([RunCommandTool()]).execute(call("run_command", command="ls"), ctx)

    assert result.is_error
    assert result.content == "Песочница для выполнения команд не настроена"


async def test_child_python_writes_utf8(tmp_path: Path) -> None:
    sandbox = LocalSandbox(tmp_path)

    result = await sandbox.run(f"{PY} -c \"print('привет, мир')\"")

    assert result.stdout.strip() == "привет, мир"


async def test_local_commands_do_not_inherit_github_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASSISTANT_GITHUB_TOKEN", "test-value")
    sandbox = LocalSandbox(tmp_path)
    result = await sandbox.run(
        f'''{PY} -c "import os; print('ASSISTANT_GITHUB_TOKEN' in os.environ)"'''
    )
    assert result.exit_code == 0 and result.stdout.strip() == "False"
