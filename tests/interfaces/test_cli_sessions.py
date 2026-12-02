"""Проверки разбора аргументов CLI и выбора сессии по проекту."""

from pathlib import Path

import pytest

from assistant.harness.session_index import SessionIndex
from assistant.interfaces.cli import CliOptions, parse_cli_args, resolve_session


def test_parse_cli_args_defaults() -> None:
    options = parse_cli_args([])
    assert options == CliOptions(new=False, resume=None, list=False)


def test_parse_cli_args_flags() -> None:
    assert parse_cli_args(["--new"]).new is True
    assert parse_cli_args(["-n"]).new is True
    assert parse_cli_args(["--resume", "abc123"]).resume == "abc123"
    assert parse_cli_args(["-r", "abc123"]).resume == "abc123"
    assert parse_cli_args(["--list"]).list is True
    assert parse_cli_args(["--continue"]).new is False


def test_parse_cli_args_is_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        parse_cli_args(["--new", "--resume", "x"])


def test_resolve_new_session(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")

    session_id = resolve_session(index, "C:/proj", CliOptions(new=True))

    assert index.get(session_id) is not None


def test_resolve_explicit_resume(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")
    assert resolve_session(index, "C:/proj", CliOptions(resume="abc")) == "abc"


def test_resolve_default_continues_latest(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")
    session_id = index.new_session("C:/proj")

    assert resolve_session(index, "C:/proj", CliOptions()) == session_id


def test_resolve_default_uses_legacy_when_index_empty(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")

    assert resolve_session(index, "C:/proj", CliOptions(), legacy_available=True) == "console"


def test_resolve_default_starts_new_when_nothing_exists(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")

    session_id = resolve_session(index, "C:/proj", CliOptions())

    assert session_id != "console"
    assert index.get(session_id) is not None
