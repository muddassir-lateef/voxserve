"""Fake ASR backends that mirror how the real runtimes differ."""

import asyncio
from collections.abc import AsyncGenerator, Sequence

import numpy as np

from voxserve.backends.base import Capabilities
from voxserve.backends.types import AsrChunk, AsrRequest, Feature, Leg, Word
from voxserve.config import ModelConfig


class _FakeAsr:
    leg = Leg.ASR

    def __init__(self) -> None:
        self.events: list[str] = []
        self.active = 0

    def load(self, cfg: ModelConfig) -> None:
        self.events.append("load")

    def warmup(self) -> None:
        self.events.append("warmup")

    def unload(self) -> None:
        self.events.append("unload")

    async def infer(self, req: AsrRequest) -> AsyncGenerator[AsrChunk]:
        self.active += 1
        try:
            if not isinstance(req.audio, np.ndarray):
                async for _ in req.audio:
                    yield AsrChunk("hallo", is_final=False)
            await asyncio.sleep(0)
            words = (Word("hallo", 0.0, 0.4),) if req.timestamps else None
            yield AsrChunk("hallo welt", is_final=True, words=words)
        finally:
            self.active -= 1


class StreamOrBatchAsr(_FakeAsr):
    """Like vLLM: streams, or batches, never both. No timestamps."""

    name = "stream_or_batch"

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.STREAMING}, {Feature.BATCHING})

    async def infer_batch(self, reqs: Sequence[AsrRequest]) -> list[AsrChunk]:
        return [AsrChunk(f"text {i}", is_final=True) for i, _ in enumerate(reqs)]


class BatchTimestampsAsr(StreamOrBatchAsr):
    """Like transformers: batches with timestamps, cannot stream."""

    name = "batch_timestamps"

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.BATCHING, Feature.TIMESTAMPS})


class BasicAsr(_FakeAsr):
    """Like the ONNX export: one utterance at a time and nothing else."""

    name = "basic"

    def capabilities(self) -> Capabilities:
        return Capabilities.of(())


class NeedsMissingRuntime(BasicAsr):
    name = "missing_runtime"

    def load(self, cfg: ModelConfig) -> None:
        raise ModuleNotFoundError("No module named 'vllm'", name="vllm")


class LyingAsr(_FakeAsr):
    """Reports batching without implementing it."""

    name = "lying"

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.BATCHING})
