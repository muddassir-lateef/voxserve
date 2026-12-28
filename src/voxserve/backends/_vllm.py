"""One vLLM engine inside a replica. Shared by the ASR and LLM backends."""

import uuid
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from voxserve.backends._gpu import one_load_at_a_time
from voxserve.backends._loop import LoopThread
from voxserve.config import ModelConfig


class EngineOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu_memory_utilization: float = Field(gt=0, lt=1)
    """Share of the whole card for this engine, weights included. Has no default
    on purpose: vLLM's own is 0.9, which starves the other models."""
    max_model_len: int
    """Longest prompt plus reply, in tokens."""
    max_num_seqs: int = 64
    max_num_batched_tokens: int | None = None
    """Tokens per step. Fewer need less working memory. None leaves it to vLLM."""
    dtype: str = "bfloat16"


@dataclass(frozen=True, slots=True)
class Piece:
    text: str
    finish_reason: str | None
    tokens: int


class Engine:
    def __init__(self, cfg: ModelConfig, opts: EngineOptions, **engine_args: Any) -> None:
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        args = AsyncEngineArgs(
            model=cfg.model_id,
            revision=cfg.revision,
            tokenizer_revision=cfg.revision,
            # Stay in this replica. Inside Ray, vLLM might start its own actors.
            distributed_executor_backend="uni",
            **opts.model_dump(exclude_none=True),
            **engine_args,
        )

        async def build() -> Any:
            return AsyncLLM.from_engine_args(args)

        self._loop = LoopThread()
        with one_load_at_a_time():
            self._llm = self._loop.run(build())
        self.tokenizer: Any = self._llm.get_tokenizer()

    async def generate(
        self, prompt: Mapping[str, Any], *, max_tokens: int, temperature: float
    ) -> AsyncGenerator[Piece]:
        """Stream new text. Closing the generator aborts the request in the engine."""
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            max_tokens=max_tokens, temperature=temperature, output_kind=RequestOutputKind.DELTA
        )
        request_id = uuid.uuid4().hex
        stream = self._loop.stream(lambda: self._llm.generate(prompt, params, request_id))
        async with aclosing(stream) as outputs:
            async for output in outputs:
                [completion] = output.outputs
                yield Piece(completion.text, completion.finish_reason, len(completion.token_ids))

    def shutdown(self) -> None:
        self._llm.shutdown()
        self._loop.close()
