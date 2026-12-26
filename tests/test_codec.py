import asyncio
import threading
import time
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from voxserve.backends._codec import SAMPLES_PER_FRAME, Chunking, speak
from voxserve.backends._thread import stream_in_thread
from voxserve.backends.tts_transformers import (
    Options,
    Stopped,
    TransformersTts,
    _Generation,
    _Slots,
)
from voxserve.backends.types import Pcm, TtsRequest


def decode(frames: Sequence[int]) -> Pcm:
    """Every sample of a frame holds that frame's number."""
    return np.repeat(np.array(frames, dtype=np.float32), SAMPLES_PER_FRAME)


@pytest.mark.parametrize("count", [0, 1, 4, 5, 16, 100])
def test_chunks_join_into_the_whole_utterance(count: int) -> None:
    [whole] = speak(range(count), decode, None)
    parts = list(speak(range(count), decode, Chunking(4, 12)))
    assert whole.is_final and len(whole.audio) == count * SAMPLES_PER_FRAME
    assert np.array_equal(np.concatenate([p.audio for p in parts]), whole.audio)
    assert [p.is_final for p in parts] == [False] * (len(parts) - 1) + [True]
    if count == 100:
        frames = [len(p.audio) // SAMPLES_PER_FRAME for p in parts]
        assert frames[:10] == [4, 5, 6, 7, 8, 9, 10, 11, 12, 12]


class FakePackage(TransformersTts):
    """Runs the real threading around a stand-in for the model."""

    def __init__(self, max_parallel: int = 1, fail: bool = False) -> None:
        self._opts = Options(max_parallel=max_parallel)
        self._running = _Generation()
        self._slots = _Slots(max_parallel)
        self._rows = None
        self.fail = fail
        self.active = self.most = 0
        self.lock = threading.Lock()

    def _generate(self, reqs: Sequence[TtsRequest]) -> list[Any]:
        with self.lock:
            self.active += 1
            self.most = max(self.most, self.active)
        try:
            for frame in range(int(reqs[0].text)):
                if self._running.stop and self._running.stop.is_set():
                    raise Stopped
                time.sleep(0.001)
                assert self._running.frames
                self._running.frames.put(frame)
            if self.fail:
                raise ValueError("boom")
        finally:
            with self.lock:
                self.active -= 1
        return []

    def _decode(self, frames: Any) -> Pcm:
        return decode(frames)


def ask(frames: int) -> TtsRequest:
    return TtsRequest(str(frames), "German", "Vivian", stream=True)


async def collect(tts: FakePackage, frames: int) -> Pcm:
    return np.concatenate([c.audio async for c in tts.infer(ask(frames))])


def test_parallel_sentences_do_not_mix() -> None:
    tts = FakePackage(max_parallel=2)

    async def scenario() -> list[Pcm]:
        return await asyncio.gather(*(collect(tts, n) for n in (30, 40, 50)))

    for frames, audio in zip((30, 40, 50), asyncio.run(scenario()), strict=True):
        assert np.array_equal(audio, decode(range(frames)))
    assert tts.most == 2


def test_stopping_ends_running_and_waiting_generations() -> None:
    tts = FakePackage(max_parallel=1)

    async def scenario() -> None:
        running, waiting = tts.infer(ask(100_000)), tts.infer(ask(100_000))
        await anext(running)
        queued = asyncio.ensure_future(anext(waiting))
        await asyncio.sleep(0.05)
        queued.cancel()
        async with asyncio.timeout(2):
            await asyncio.wait([queued])
            await running.aclose()
        assert tts.active == 0
        assert len(await collect(tts, 5)) == 5 * SAMPLES_PER_FRAME, "the slot is free again"

    asyncio.run(scenario())


def test_model_errors_reach_the_caller() -> None:
    with pytest.raises(ValueError, match="boom"):
        asyncio.run(collect(FakePackage(fail=True), 20))


def test_streams_do_not_queue_for_the_shared_thread_pool() -> None:
    together = threading.Barrier(12)

    def work(stop: threading.Event) -> Generator[int]:
        together.wait(timeout=2)  # breaks unless all 12 run at once
        yield 1

    async def one() -> list[int]:
        return [n async for n in stream_in_thread(work)]

    async def scenario() -> list[list[int]]:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        return await asyncio.gather(*(one() for _ in range(12)))

    assert asyncio.run(scenario()) == [[1]] * 12
