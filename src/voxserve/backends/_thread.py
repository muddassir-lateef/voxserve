"""Run blocking model code in a thread, with a reliable way to stop it."""

import asyncio
import threading
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import closing


class _Done:
    def __init__(self, error: BaseException | None) -> None:
        self.error = error


async def stream_in_thread[T](
    work: Callable[[threading.Event], Generator[T]],
) -> AsyncGenerator[T]:
    """Yield from `work(stop)` without blocking the event loop.

    Closing this generator sets `stop` and waits for the thread to finish, so
    once `aclose` returns the model is idle. `work` must check `stop` between
    steps; the longest single step bounds the cancellation latency.

    Each call has a thread of its own. The loop's shared pool is sized by CPUs:
    in a Ray replica with one CPU it ran 5 calls, and the rest waited unseen.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[T | _Done] = asyncio.Queue()
    stop = threading.Event()
    idle = asyncio.Event()

    def run() -> None:
        error: BaseException | None = None
        try:
            with closing(work(stop)) as items:
                for item in items:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                    if stop.is_set():
                        break
        except BaseException as exc:
            error = exc
        loop.call_soon_threadsafe(queue.put_nowait, _Done(error))
        loop.call_soon_threadsafe(idle.set)

    threading.Thread(target=run, daemon=True).start()
    try:
        while not isinstance(item := await queue.get(), _Done):
            yield item
        if item.error is not None:
            raise item.error
    finally:
        stop.set()
        await idle.wait()
