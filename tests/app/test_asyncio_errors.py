from __future__ import annotations

import asyncio
from typing import Any, cast

from assistant.app.asyncio_errors import (
    install_transport_reset_filter,
    is_ignorable_connection_reset,
)


def _context(
    exc: BaseException | None,
    callback_name: str = "_call_connection_lost",
) -> dict[str, Any]:
    def named_callback() -> None: ...

    named_callback.__name__ = callback_name
    named_callback.__qualname__ = callback_name
    handle = type("Handle", (), {"_callback": named_callback})()
    return {
        "exception": exc,
        "handle": handle,
        "message": "Exception in callback _ProactorBasePipeTransport._call_connection_lost",
    }


class _FakeLoop:
    def __init__(self) -> None:
        self.handler: Any = None
        self.default_calls: list[dict[str, Any]] = []

    def get_exception_handler(self) -> Any:
        return self.handler

    def set_exception_handler(self, handler: Any) -> None:
        self.handler = handler

    def default_exception_handler(self, context: dict[str, Any]) -> None:
        self.default_calls.append(context)


def test_windows_reset_in_connection_lost_is_ignorable() -> None:
    exc = ConnectionResetError(10054, "An existing connection was forcibly closed")

    assert is_ignorable_connection_reset(_context(exc))


def test_other_exceptions_are_not_ignorable() -> None:
    assert not is_ignorable_connection_reset(_context(ValueError("boom")))
    assert not is_ignorable_connection_reset(_context(ConnectionResetError(104, "reset")))
    assert not is_ignorable_connection_reset({"exception": None, "message": ""})


def test_reset_outside_connection_lost_is_not_ignorable() -> None:
    exc = ConnectionResetError(10054, "reset")
    context = _context(exc, callback_name="handle_request")
    context["message"] = "Exception in callback handle_request"

    assert not is_ignorable_connection_reset(context)


def test_filter_skips_reset_and_keeps_other_errors_visible() -> None:
    loop = _FakeLoop()
    install_transport_reset_filter(cast(asyncio.AbstractEventLoop, loop))

    assert loop.handler is not None
    loop.handler(loop, _context(ConnectionResetError(10054, "reset")))
    assert loop.default_calls == []

    error = ValueError("boom")
    loop.handler(loop, {"exception": error, "message": "Exception in callback work"})
    assert loop.default_calls == [{"exception": error, "message": "Exception in callback work"}]


def test_filter_delegates_to_previous_handler() -> None:
    loop = _FakeLoop()
    seen: list[dict[str, Any]] = []

    def previous(_loop: Any, context: dict[str, Any]) -> None:
        seen.append(context)

    loop.set_exception_handler(previous)

    install_transport_reset_filter(cast(asyncio.AbstractEventLoop, loop))

    loop.handler(loop, {"exception": ValueError("boom"), "message": "boom"})
    loop.handler(loop, _context(ConnectionResetError(10054, "reset")))

    assert len(seen) == 1
    assert isinstance(seen[0]["exception"], ValueError)
