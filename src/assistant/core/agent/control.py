from __future__ import annotations

import asyncio
from collections.abc import Awaitable


class RunCancelledError(Exception):
    pass


class RunControl:
    def __init__(self) -> None:
        self._cancelled = asyncio.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled:
            raise RunCancelledError

    async def guard[T](self, awaitable: Awaitable[T]) -> T:
        work = asyncio.ensure_future(awaitable)
        if self.is_cancelled:
            await _cancel_and_wait(work)
            raise RunCancelledError
        waiter = asyncio.ensure_future(self._cancelled.wait())
        try:
            await asyncio.wait({work, waiter}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            work.cancel()
            waiter.cancel()
            raise
        if work.done():
            waiter.cancel()
            return work.result()
        await _cancel_and_wait(work)
        raise RunCancelledError


async def _cancel_and_wait[T](future: asyncio.Future[T]) -> None:
    future.cancel()
    await asyncio.gather(future, return_exceptions=True)
