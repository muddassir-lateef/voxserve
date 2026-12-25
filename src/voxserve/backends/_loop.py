"""Run an asyncio engine on its own event loop, usable from any other loop."""

import asyncio
import threading
from collections.abc import AsyncGenerator, Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from typing import Any


def run_apart(work: Coroutine[Any, Any, None]) -> None:
    """Block until `work` is done. Unlike `asyncio.run`, this also works where a
    loop is already running, as in the constructor of a Ray Serve replica."""
    with ThreadPoolExecutor(1) as pool:
        pool.submit(asyncio.run, work).result()


class _Done:
    def __init__(self, error: BaseException | None) -> None:
        self.error = error


class LoopThread:
    """An engine binds to the loop it first runs on. Loading and warm-up happen
    before the application's loop serves requests, so the engine gets its own."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def run[T](self, work: Coroutine[Any, Any, T]) -> T:
        """Run `work` there and block until it is done."""
        return asyncio.run_coroutine_threadsafe(work, self._loop).result()

    async def stream[T](self, make: Callable[[], AsyncGenerator[T]]) -> AsyncGenerator[T]:
        """Yield from `make()`, which runs on the engine's loop.

        Closing this generator cancels it there, and returns only once its own
        cleanup has finished.
        """
        here = asyncio.get_running_loop()
        queue: asyncio.Queue[T | _Done] = asyncio.Queue()
        ended = asyncio.Event()
        task: asyncio.Task[None] | None = None

        async def pump() -> None:
            async with aclosing(make()) as items:
                async for item in items:
                    here.call_soon_threadsafe(queue.put_nowait, item)

        def finish(done: asyncio.Task[None]) -> None:
            error = None if done.cancelled() else done.exception()
            here.call_soon_threadsafe(queue.put_nowait, _Done(error))
            here.call_soon_threadsafe(ended.set)

        def launch() -> None:
            nonlocal task
            task = self._loop.create_task(pump())
            # A callback, because a task cancelled before it starts runs no code.
            task.add_done_callback(finish)

        def cancel() -> None:
            assert task  # `launch` was queued first
            task.cancel()

        self._loop.call_soon_threadsafe(launch)
        try:
            while not isinstance(item := await queue.get(), _Done):
                yield item
            if item.error is not None:
                raise item.error
        finally:
            if not ended.is_set():
                self._loop.call_soon_threadsafe(cancel)
                await ended.wait()

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()
