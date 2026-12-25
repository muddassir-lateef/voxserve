"""vLLM backends: declared so their limits are known, implemented in Phase 2."""

from collections.abc import AsyncGenerator, Sequence

from voxserve.backends.base import Capabilities
from voxserve.backends.errors import BackendUnavailable
from voxserve.backends.types import (
    AsrChunk,
    AsrRequest,
    Feature,
    Leg,
    LlmChunk,
    LlmRequest,
)
from voxserve.config import ModelConfig

PENDING = "the vllm backend is not implemented yet (Phase 2)"


class VllmAsr:
    leg = Leg.ASR
    name = "vllm"

    def capabilities(self) -> Capabilities:
        # From the model card: streaming excludes batching and timestamps.
        return Capabilities.of({Feature.STREAMING}, {Feature.BATCHING})

    def load(self, cfg: ModelConfig) -> None:
        raise BackendUnavailable(PENDING)

    def warmup(self) -> None: ...

    def unload(self) -> None: ...

    def infer(self, req: AsrRequest) -> AsyncGenerator[AsrChunk]:
        raise BackendUnavailable(PENDING)

    async def infer_batch(self, reqs: Sequence[AsrRequest]) -> list[AsrChunk]:
        raise BackendUnavailable(PENDING)


class VllmLlm:
    leg = Leg.LLM
    name = "vllm"

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.STREAMING, Feature.TOOLS})

    def load(self, cfg: ModelConfig) -> None:
        raise BackendUnavailable(PENDING)

    def warmup(self) -> None: ...

    def unload(self) -> None: ...

    def infer(self, req: LlmRequest) -> AsyncGenerator[LlmChunk]:
        raise BackendUnavailable(PENDING)
