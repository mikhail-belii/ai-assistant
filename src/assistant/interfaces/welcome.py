"""Оформление консольного чата: цвет, баннер и приветственная рамка.

Цвет включается только в настоящем терминале (не в пайпе/тестах) и отключается
переменными ``NO_COLOR`` или ``ASSISTANT_NO_COLOR``. Акцентный цвет задаётся
через ``ASSISTANT_UI_COLOR``: именем (orange, blue, green, …), кодом 256-цветной
палитры (0–255) или HEX-строкой (#RRGGBB). На Windows включаем поддержку ANSI
через консольный режим. Если stdout не умеет выводить псевдографику, рамка и
маркеры откатываются к ASCII.
"""

from __future__ import annotations

import os
import sys

RESET = "\x1b[0m"
BOLD = "1"

DEFAULT_ACCENT = "38;5;212"

NAMED_COLORS: dict[str, str] = {
    "orange": "38;5;209",
    "blue": "38;5;75",
    "cyan": "38;5;80",
    "green": "38;5;114",
    "purple": "38;5;141",
    "pink": "38;5;212",
    "red": "38;5;203",
    "yellow": "38;5;221",
    "gray": "38;5;245",
    "grey": "38;5;245",
    "white": "38;5;255",
}

BANNER = r"""
    _    ____ ____ ___ ____ _____  _    _   _ _____
   / \  / ___/ ___|_ _/ ___|_   _|/ \  | \ | |_   _|
  / _ \ \___ \___ \| |\___ \ | | / _ \ |  \| | | |
 / ___ \ ___) |__) | | ___) || |/ ___ \| |\  | | |
/_/   \_\____/____/___|____/ |_/_/   \_\_| \_| |_|
"""

_windows_vt: bool | None = None


def _enable_windows_vt() -> bool:
    global _windows_vt
    if _windows_vt is not None:
        return _windows_vt
    _windows_vt = False
    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
                _windows_vt = True
        except Exception:
            _windows_vt = False
    return _windows_vt


def supports_color() -> bool:
    if os.environ.get("NO_COLOR") or os.environ.get("ASSISTANT_NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    if not getattr(sys.stdout, "isatty", lambda: False)():
        return False
    return sys.platform != "win32" or _enable_windows_vt()


def _supports_unicode() -> bool:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "╭─│╮╰╯›·…".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def resolve_accent(spec: str | None) -> str:
    """Превратить настройку цвета в ANSI-код (имя, 0–255 или #RRGGBB)."""
    if not spec:
        return DEFAULT_ACCENT
    value = spec.strip()
    named = NAMED_COLORS.get(value.lower())
    if named is not None:
        return named
    if value.startswith("#") and len(value) == 7:
        try:
            red = int(value[1:3], 16)
            green = int(value[3:5], 16)
            blue = int(value[5:7], 16)
        except ValueError:
            return DEFAULT_ACCENT
        return f"38;2;{red};{green};{blue}"
    if value.isdigit() and 0 <= int(value) <= 255:
        return f"38;5;{int(value)}"
    return DEFAULT_ACCENT


def paint(text: str, *codes: str) -> str:
    if not supports_color() or not codes:
        return text
    return f"\x1b[{';'.join(codes)}m{text}{RESET}"


def _plural_history(count: int) -> str:
    if count % 10 == 1 and count % 100 != 11:
        word = "сообщение"
    elif count % 10 in {2, 3, 4} and count % 100 not in {12, 13, 14}:
        word = "сообщения"
    else:
        word = "сообщений"
    return f"{count} {word}"


def _truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    ellipsis = "…" if _supports_unicode() else "..."
    return text[: max(0, width - len(ellipsis))] + ellipsis


def _box(lines: list[str], accent: str) -> str:
    if _supports_unicode():
        top_left, top_right = "╭", "╮"
        bottom_left, bottom_right = "╰", "╯"
        horizontal, vertical = "─", "│"
    else:
        top_left = top_right = bottom_left = bottom_right = "+"
        horizontal, vertical = "-", "|"
    inner = max((len(line) for line in lines), default=0)
    top = top_left + horizontal * (inner + 2) + top_right
    bottom = bottom_left + horizontal * (inner + 2) + bottom_right
    rendered = [paint(top, accent)]
    for index, line in enumerate(lines):
        padded = f"{line:<{inner}}"
        content = paint(padded, BOLD) if index == 0 and padded else padded
        rendered.append(f"{paint(vertical, accent)} {content} {paint(vertical, accent)}")
    rendered.append(paint(bottom, accent))
    return "\n".join(rendered)


def render_welcome(
    *,
    project: str,
    model: str,
    session: str,
    history: int,
    accent: str | None = None,
    width: int = 54,
) -> str:
    color = resolve_accent(accent)
    rows = [
        ("проект", project),
        ("модель", model),
        ("сессия", session),
        ("история", _plural_history(history)),
    ]
    label_width = max(len(label) for label, _ in rows)
    value_width = max(0, width - label_width - 4)
    lines = ["* Добро пожаловать в Assistant", ""]
    for label, value in rows:
        lines.append(f"{label:<{label_width}}  {_truncate(value, value_width)}")
    lines.append("")
    lines.append("/help — команды   ·   /exit — выход")
    banner = "\n".join(line.rstrip() for line in BANNER.strip("\n").splitlines())
    return f"{paint(banner, color)}\n\n{_box(lines, color)}"


def prompt_text(accent: str | None = None) -> str:
    arrow = "›" if _supports_unicode() else ">"
    return paint(f"Вы {arrow} ", resolve_accent(accent), BOLD)
