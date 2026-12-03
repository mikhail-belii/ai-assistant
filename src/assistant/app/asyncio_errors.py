from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

# WinError 10054 — «удалённая сторона сбросила соединение».
WINDOWS_CONNECTION_RESET = 10054


def is_ignorable_connection_reset(context: Mapping[str, Any]) -> bool:
    """Отличает шум закрытия сокета от реальной ошибки приложения.

    На Windows ``ProactorEventLoop`` в ``_call_connection_lost`` вызывает
    ``socket.shutdown()`` без обработки ошибок. Если прокси Docker уже сбросил
    соединение, stdlib пишет ``ERROR asyncio: Exception in callback``, хотя
    запрос к этому моменту завершён. Такая запись не означает сбой задачи.
    """
    exc = context.get("exception")
    if not isinstance(exc, ConnectionResetError):
        return False
    code = getattr(exc, "winerror", None) or exc.errno
    if code != WINDOWS_CONNECTION_RESET:
        return False
    return _is_connection_lost_callback(context)


def _is_connection_lost_callback(context: Mapping[str, Any]) -> bool:
    handle = context.get("handle")
    callback = getattr(handle, "_callback", None)
    name = getattr(callback, "__qualname__", "") or ""
    if "_call_connection_lost" in name:
        return True
    return "_call_connection_lost" in str(context.get("message", ""))


def install_transport_reset_filter(loop: asyncio.AbstractEventLoop | None = None) -> None:
    """Ставит обработчик, который не засоряет лог сбросами сокетов.

    Все остальные ошибки уходят прежнему обработчику (или стандартному),
    поэтому реальные сбои в callback-ах остаются видимыми.
    """
    loop = loop if loop is not None else asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def handler(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        if is_ignorable_connection_reset(context):
            logger.debug("Сброс соединения при закрытии сокета: %s", context.get("message"))
            return
        if previous is not None:
            previous(_loop, context)
        else:
            _loop.default_exception_handler(context)

    loop.set_exception_handler(handler)
