"""Qwen3-ASR on HuggingFace transformers: batching, and optional word timings."""

import asyncio
import threading
from collections.abc import AsyncGenerator, Generator, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from voxserve.backends._gpu import one_load_at_a_time
from voxserve.backends._thread import stream_in_thread
from voxserve.backends.base import Capabilities
from voxserve.backends.errors import UnsupportedCapability
from voxserve.backends.types import AsrChunk, AsrRequest, Feature, Leg, Word
from voxserve.config import CommitSha, ModelConfig


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: str = "cpu"
    dtype: str = "float32"
    threads: int = 4
    max_new_tokens: int = 256
    # Timings come from a second model, loaded only if the config requires them.
    aligner_id: str = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    aligner_revision: CommitSha = "c07281df297b9905d24a508279258cccf987a064"


class TransformersAsr:
    leg = Leg.ASR
    name = "transformers"

    def __init__(self) -> None:
        self._aligner: tuple[Any, Any] | None = None

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.BATCHING, Feature.TIMESTAMPS})

    def load(self, cfg: ModelConfig) -> None:
        import torch
        import transformers as hf

        self._opts = opts = Options.model_validate(cfg.options)
        with one_load_at_a_time(opts.device):
            self._load(cfg, opts, torch, hf)

    def _load(self, cfg: ModelConfig, opts: Options, torch: Any, hf: Any) -> None:
        torch.set_num_threads(opts.threads)
        dtype = getattr(torch, opts.dtype)
        self._processor = hf.AutoProcessor.from_pretrained(cfg.model_id, revision=cfg.revision)
        self._model = (
            hf.AutoModelForMultimodalLM.from_pretrained(
                cfg.model_id, revision=cfg.revision, dtype=dtype
            )
            .to(opts.device)
            .eval()
        )
        if Feature.TIMESTAMPS in cfg.requires:
            pinned = {"revision": opts.aligner_revision}
            self._aligner = (
                hf.AutoProcessor.from_pretrained(opts.aligner_id, **pinned),
                hf.AutoModelForTokenClassification.from_pretrained(
                    opts.aligner_id, dtype=dtype, **pinned
                )
                .to(opts.device)
                .eval(),
            )

    def warmup(self) -> None:
        silence = np.zeros(16_000, dtype=np.float32)
        self._transcribe([AsrRequest(silence, 16_000, "German")], threading.Event())

    def unload(self) -> None:
        del self._model
        self._aligner = None

    def infer(self, req: AsrRequest) -> AsyncGenerator[AsrChunk]:
        def work(stop: threading.Event) -> Generator[AsrChunk]:
            yield from self._transcribe([req], stop)

        return stream_in_thread(work)

    async def infer_batch(self, reqs: Sequence[AsrRequest]) -> list[AsrChunk]:
        return await asyncio.to_thread(self._transcribe, reqs, threading.Event())

    def _transcribe(self, reqs: Sequence[AsrRequest], stop: threading.Event) -> list[AsrChunk]:
        import torch

        if any(r.timestamps for r in reqs) and self._aligner is None:
            raise UnsupportedCapability(
                "timestamps need the forced aligner; add `timestamps` to `requires` in the config"
            )
        if any(r.sample_rate != 16_000 for r in reqs):
            raise ValueError("expected 16000 Hz audio")

        def stopped(input_ids: Any, scores: Any, **_: Any) -> Any:
            shape = (input_ids.shape[0],)
            return torch.full(shape, stop.is_set(), dtype=torch.bool, device=input_ids.device)

        inputs = self._processor.apply_transcription_request(
            audio=[r.audio for r in reqs], language=[r.language for r in reqs]
        ).to(self._model.device, self._model.dtype)
        with torch.inference_mode():
            ids = self._model.generate(
                **inputs,
                max_new_tokens=self._opts.max_new_tokens,
                do_sample=False,
                stopping_criteria=[stopped],
            )
        if stop.is_set():
            return []
        texts = self._processor.decode(
            ids[:, inputs["input_ids"].shape[1] :], return_format="transcription_only"
        )
        return [
            AsrChunk(text, is_final=True, words=self._align(req, text) if req.timestamps else None)
            for req, text in zip(reqs, texts, strict=True)
        ]

    def _align(self, req: AsrRequest, text: str) -> tuple[Word, ...]:
        import torch

        assert self._aligner is not None
        if not text.strip():
            return ()
        processor, model = self._aligner
        inputs, words = processor.prepare_forced_aligner_inputs(
            audio=req.audio, transcript=text, language=req.language
        )
        inputs = inputs.to(model.device, model.dtype)
        with torch.inference_mode():
            logits = model(**inputs).logits
        aligned = processor.decode_forced_alignment(
            logits=logits,
            input_ids=inputs["input_ids"],
            word_lists=words,
            timestamp_token_id=model.config.timestamp_token_id,
        )[0]
        return tuple(Word(w["text"], w["start_time"], w["end_time"]) for w in aligned)
