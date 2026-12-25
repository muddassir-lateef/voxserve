"""Turn Qwen3-TTS codec frames into audio while more frames are being made."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from voxserve.backends.types import Pcm, TtsChunk

SAMPLE_RATE = 24_000
SAMPLES_PER_FRAME = 1920  # 80 ms
LEFT_CONTEXT = 25
"""Frames decoded again before each chunk so that chunks join cleanly. The
package's own decoder uses the same number between its chunks."""


@dataclass(frozen=True, slots=True)
class Chunking:
    first: int
    """Frames in the first chunk: fewer means sooner, but less of a buffer."""
    most: int
    """Chunks grow by half up to this size. A big second chunk would take longer
    to make than the small first one takes to play."""

    def after(self, size: int) -> int:
        return min(self.most, size + max(1, size // 2))


def speak[F](
    frames: Iterable[F], decode: Callable[[Sequence[F]], Pcm], chunking: Chunking | None
) -> Iterator[TtsChunk]:
    """Yield audio, ending with one final chunk. Without `chunking`, only that one."""
    made: list[F] = []
    sent = 0
    size = chunking.first if chunking else 0

    def audio() -> Pcm:
        if sent == len(made):
            return np.zeros(0, dtype=np.float32)
        context = min(sent, LEFT_CONTEXT)
        return decode(made[sent - context :])[context * SAMPLES_PER_FRAME :].astype(np.float32)

    for frame in frames:
        made.append(frame)
        if chunking and len(made) - sent >= size:
            yield TtsChunk(audio(), SAMPLE_RATE, is_final=False)
            sent = len(made)
            size = chunking.after(size)
    yield TtsChunk(audio(), SAMPLE_RATE, is_final=True)
