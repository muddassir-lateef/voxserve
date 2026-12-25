"""Qwen3-ASR on vLLM: partial transcripts while the caller is still speaking."""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing

import numpy as np

from voxserve.backends._loop import run_apart
from voxserve.backends._vllm import Engine, EngineOptions
from voxserve.backends.base import Capabilities
from voxserve.backends.errors import BackendError
from voxserve.backends.types import AsrChunk, AsrRequest, Feature, Leg
from voxserve.config import ModelConfig

# Exactly what the transformers processor builds, empty system turn included.
# vLLM's own transcription prompt leaves that turn out.
PROMPT = (
    "<|im_start|>system\n<|im_end|>\n"
    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\nlanguage {language}<asr_text>"
)


class Options(EngineOptions):
    max_new_tokens: int = 256


class VllmAsr:
    leg = Leg.ASR
    name = "vllm"

    def capabilities(self) -> Capabilities:
        # The engine adds requests to its running batch, so a partial transcript
        # does not hold up other callers. The limits on the model card (one
        # stream, no batching) belong to the `qwen-asr` package, not to vLLM.
        return Capabilities.of({Feature.STREAMING, Feature.BATCHING})

    def load(self, cfg: ModelConfig) -> None:
        opts = Options.model_validate(cfg.options)
        self._max_new_tokens = opts.max_new_tokens
        engine_opts = EngineOptions.model_validate(opts.model_dump(exclude={"max_new_tokens"}))
        self._engine = Engine(cfg, engine_opts, limit_mm_per_prompt={"audio": 1})

    def warmup(self) -> None:
        request = AsrRequest(np.zeros(16_000, dtype=np.float32), 16_000, "German")

        async def warm() -> None:
            await self._transcribe(request)

        run_apart(warm())

    def unload(self) -> None:
        self._engine.shutdown()

    async def infer(self, req: AsrRequest) -> AsyncGenerator[AsrChunk]:
        yield await self._transcribe(req)

    async def infer_batch(self, reqs: Sequence[AsrRequest]) -> list[AsrChunk]:
        return list(await asyncio.gather(*(self._transcribe(req) for req in reqs)))

    async def _transcribe(self, req: AsrRequest) -> AsrChunk:
        if req.sample_rate != 16_000:
            raise ValueError("expected 16000 Hz audio")
        prompt = {
            "prompt_token_ids": self._engine.tokenizer.encode(
                PROMPT.format(language=req.language), add_special_tokens=False
            ),
            "multi_modal_data": {"audio": req.audio},
        }
        text, reason = "", None
        pieces = self._engine.generate(prompt, max_tokens=self._max_new_tokens, temperature=0)
        async with aclosing(pieces):
            async for piece in pieces:
                text, reason = text + piece.text, piece.finish_reason
        if reason is None:
            raise BackendError("vLLM ended the transcript early")
        return AsrChunk(text.strip(), is_final=True)
