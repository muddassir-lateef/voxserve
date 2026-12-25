"""Qwen3-TTS on the official `qwen-tts` package, which runs on transformers."""

import asyncio
import threading
from collections.abc import AsyncGenerator, Generator, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from voxserve.backends._gpu import one_load_at_a_time
from voxserve.backends._thread import stream_in_thread
from voxserve.backends.base import Capabilities
from voxserve.backends.types import Feature, Leg, TtsChunk, TtsRequest
from voxserve.config import ModelConfig


class Stopped(Exception):
    """Raised inside the model to abandon a generation."""


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: str = "cpu"
    dtype: str = "float32"
    threads: int = 4
    max_new_tokens: int = 400


class TransformersTts:
    leg = Leg.TTS
    name = "transformers"

    def capabilities(self) -> Capabilities:
        # Not streaming: the package only returns finished audio. Its
        # `non_streaming_mode=False` simulates streaming *text input*.
        return Capabilities.of({Feature.BATCHING})

    def load(self, cfg: ModelConfig) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        self._opts = opts = Options.model_validate(cfg.options)
        torch.set_num_threads(opts.threads)
        with one_load_at_a_time(opts.device):
            self._tts = Qwen3TTSModel.from_pretrained(
                cfg.model_id,
                revision=cfg.revision,
                device_map=opts.device,
                dtype=getattr(torch, opts.dtype),
            )
        self._lock = threading.Lock()
        self._voice = self._tts.get_supported_speakers()[0]

    def warmup(self) -> None:
        self._synthesise([TtsRequest("Hallo.", "German", self._voice)], threading.Event())

    def unload(self) -> None:
        del self._tts

    def infer(self, req: TtsRequest) -> AsyncGenerator[TtsChunk]:
        def work(stop: threading.Event) -> Generator[TtsChunk]:
            yield from self._synthesise([req], stop)

        return stream_in_thread(work)

    async def infer_batch(self, reqs: Sequence[TtsRequest]) -> list[TtsChunk]:
        return await asyncio.to_thread(self._synthesise, reqs, threading.Event())

    def _synthesise(self, reqs: Sequence[TtsRequest], stop: threading.Event) -> list[TtsChunk]:
        import torch

        def check(*_: Any) -> None:
            if stop.is_set():
                raise Stopped

        # The package drops generation arguments it does not know, including
        # stopping criteria, so a hook on the talker is what allows barge-in.
        # The hook is shared state, hence the lock.
        with self._lock:
            hook = self._tts.model.talker.register_forward_pre_hook(check)
            try:
                with torch.inference_mode():
                    wavs, rate = self._tts.generate_custom_voice(
                        text=[r.text for r in reqs],
                        language=[r.language for r in reqs],
                        speaker=[r.voice for r in reqs],
                        max_new_tokens=self._opts.max_new_tokens,
                    )
            except Stopped:
                return []
            finally:
                hook.remove()
        return [TtsChunk(np.asarray(w, dtype=np.float32), rate, is_final=True) for w in wavs]
