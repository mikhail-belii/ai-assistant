"""Проверки приветственного экрана CLI."""

import pytest

from assistant.interfaces.welcome import (
    DEFAULT_ACCENT,
    paint,
    prompt_text,
    render_welcome,
    resolve_accent,
)


def test_resolve_accent_variants() -> None:
    assert resolve_accent(None) == DEFAULT_ACCENT
    assert resolve_accent("blue") == "38;5;75"
    assert resolve_accent("40") == "38;5;40"
    assert resolve_accent("#ff8800") == "38;2;255;136;0"
    assert resolve_accent("nonsense") == DEFAULT_ACCENT


def test_welcome_shows_context_without_color(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")

    text = render_welcome(project="FroGun", model="deepseek-flash", session="abc123", history=2)

    assert "FroGun" in text
    assert "deepseek-flash" in text
    assert "abc123" in text
    assert "2 сообщения" in text
    assert "\x1b[" not in text


def test_welcome_plural_forms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")

    assert "1 сообщение" in render_welcome(project="p", model="m", session="s", history=1)
    assert "5 сообщений" in render_welcome(project="p", model="m", session="s", history=5)


def test_paint_and_prompt_plain_without_color(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")

    assert paint("текст", "1") == "текст"
    assert "Вы" in prompt_text()
    assert "\x1b[" not in prompt_text()
