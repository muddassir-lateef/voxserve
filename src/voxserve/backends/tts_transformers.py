"""Qwen3-TTS on the official `qwen-tts` package, which runs on transformers.

The package only returns finished audio. Its talker model does return the codes
of each 80 ms frame from every step, though, so a hook on it is enough to stream.
"""

import asyncio
import sys
import threading
from collections.abc import AsyncGenerator, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import SimpleQueue
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from voxserve.backends._codec import LEFT_CONTEXT, SAMPLE_RATE, Chunking, speak
from voxserve.backends._gpu import one_load_at_a_time
from voxserve.backends._qwen_tts_fast import (
    Decoder,
    PromptReady,
    Sampling,
    Talker,
    stop_at_the_prompt,
)
from voxserve.backends._rows import Rows
from voxserve.backends._thread import stream_in_thread
from voxserve.backends.base import Capabilities
from voxserve.backends.types import Feature, Leg, Pcm, TtsChunk, TtsRequest
from voxserve.config import ModelConfig


class Stopped(Exception):
    """Raised inside the model to abandon a generation."""


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: str = "cpu"
    dtype: str = "float32"
    threads: int = 4
    max_new_tokens: int = 400
    first_chunk_frames: int = Field(default=4, ge=1)
    chunk_frames: int = Field(default=12, ge=1)
    max_parallel: int = Field(default=1, ge=1)
    """Sentences generated at the same time. Others wait."""
    compiled: bool = False
    """Generate all sentences together on compiled code. For GPUs: on a CPU the
    larger batch costs more than it saves."""


class _Generation(threading.local):
    """What the hooks should do for the generation running on this thread."""

    stop: threading.Event | None = None
    frames: "SimpleQueue[Any] | None" = None


class _Slots:
    """Up to `count` single requests at once, or one batch alone. The package
    keeps a position offset on the model, which only batches change."""

    def __init__(self, count: int) -> None:
        self._count = count
        self._free = threading.Semaphore(count)
        self._batches = threading.Lock()

    @contextmanager
    def one(self, stop: threading.Event) -> Generator[None]:
        while not self._free.acquire(timeout=0.02):
            if stop.is_set():
                raise Stopped
        try:
            yield
        finally:
            self._free.release()

    @contextmanager
    def all(self) -> Generator[None]:
        with self._batches:  # two batches collecting slots would block each other
            for _ in range(self._count):
                self._free.acquire()
        try:
            yield
        finally:
            self._free.release(self._count)


class TransformersTts:
    leg = Leg.TTS
    name = "transformers"

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.STREAMING}, {Feature.BATCHING})

    def load(self, cfg: ModelConfig) -> None:
        self._opts = opts = Options.model_validate(cfg.options)
        # Compiling allocates memory too, so the lock covers everything.
        with one_load_at_a_time(opts.device):
            self._load(cfg, opts)

    def _load(self, cfg: ModelConfig, opts: Options) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        torch.set_num_threads(opts.threads)
        self._tts = Qwen3TTSModel.from_pretrained(
            cfg.model_id,
            revision=cfg.revision,
            device_map=opts.device,
            dtype=getattr(torch, opts.dtype),
        )
        self._running = _Generation()
        self._slots = _Slots(opts.max_parallel)
        self._voice = self._tts.get_supported_speakers()[0]

        # The package drops generation arguments it does not know, including
        # stopping criteria and streamers. Hooks are the way in.
        def check(*_: Any) -> None:
            if self._running.stop and self._running.stop.is_set():
                raise Stopped

        def collect(_module: Any, _args: Any, output: Any) -> None:
            codes = output.hidden_states[1]  # None on the first step, the prompt
            if codes is not None and self._running.frames:
                self._running.frames.put(codes[0])

        talker = self._tts.model.talker
        self._rows: Rows | None = None
        self._fast_decoder: Decoder | None = None
        if opts.compiled:
            sampling = Sampling.of(self._tts._merge_generate_kwargs())
            stop_at_the_prompt(talker)
            model = Talker(self._tts.model, sampling, opts.max_parallel)
            model.warm_up(self._prompt(TtsRequest("Hallo.", "German", self._voice)))
            self._rows = Rows(model, opts.max_parallel)
            largest = LEFT_CONTEXT + max(opts.first_chunk_frames, opts.chunk_frames)
            self._fast_decoder = Decoder(self._tts.model.speech_tokenizer, largest)
            # Python hands its lock between threads every 5 ms by default, long
            # compared with one model step. Decoding would stall the talker.
            sys.setswitchinterval(0.0002)
            return
        talker.register_forward_pre_hook(check)
        talker.register_forward_hook(collect)

    def warmup(self) -> None:
        for _ in self._stream(TtsRequest("Hallo.", "German", self._voice, True), threading.Event()):
            pass

    def unload(self) -> None:
        if self._rows:
            self._rows.close()
        del self._tts

    def infer(self, req: TtsRequest) -> AsyncGenerator[TtsChunk]:
        return stream_in_thread(lambda stop: self._stream(req, stop))

    async def infer_batch(self, reqs: Sequence[TtsRequest]) -> list[TtsChunk]:
        return await asyncio.to_thread(self._batch, reqs)

    def _batch(self, reqs: Sequence[TtsRequest]) -> list[TtsChunk]:
        if self._rows:
            with ThreadPoolExecutor(len(reqs)) as pool:
                codes = list(pool.map(lambda r: list(self._frames(r, threading.Event())), reqs))
            return [TtsChunk(self._decode(c), SAMPLE_RATE, is_final=True) for c in codes]
        with self._slots.all():
            codes = self._generate(reqs)
        return [TtsChunk(self._decode(c), SAMPLE_RATE, is_final=True) for c in codes]

    def _stream(self, req: TtsRequest, stop: threading.Event) -> Generator[TtsChunk]:
        opts = self._opts
        chunking = Chunking(opts.first_chunk_frames, opts.chunk_frames) if req.stream else None
        try:
            yield from speak(self._frames(req, stop), self._decode, chunking)
        except Stopped:
            return

    def _frames(self, req: TtsRequest, stop: threading.Event) -> Generator[Any]:
        """Generate on another thread, so decoding does not hold up the talker."""
        if self._rows:
            # The package never returns the frame of its last allowed code.
            yield from self._rows.frames(self._prompt(req), self._opts.max_new_tokens - 1, stop)
            return
        queue: SimpleQueue[Any] = SimpleQueue()

        def generate() -> None:
            self._running.stop, self._running.frames = stop, queue
            try:
                with self._slots.one(stop):
                    self._generate([req])
                queue.put(None)
            except BaseException as exc:
                queue.put(exc)

        thread = threading.Thread(target=generate, daemon=True)
        thread.start()
        try:
            while (item := queue.get()) is not None:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            thread.join()

    def _generate(self, reqs: Sequence[TtsRequest]) -> list[Any]:
        """The first half of the package's `generate_custom_voice`: codes, no audio."""
        import torch

        tts = self._tts
        languages, voices = [r.language for r in reqs], [r.voice for r in reqs]
        tts._validate_languages(languages)
        tts._validate_speakers(voices)
        with torch.inference_mode():
            codes, _ = tts.model.generate(
                input_ids=tts._tokenize_texts([tts._build_assistant_text(r.text) for r in reqs]),
                instruct_ids=[None] * len(reqs),
                languages=languages,
                speakers=voices,
                non_streaming_mode=True,
                **tts._merge_generate_kwargs(max_new_tokens=self._opts.max_new_tokens),
            )
        return list(codes)

    def _prompt(self, req: TtsRequest) -> Any:
        try:
            self._generate([req])
        except PromptReady as ready:
            length, room = ready.embeds.shape[1], Talker.LENGTH - self._opts.max_new_tokens
            if length > room:
                raise ValueError(f"text too long: {length} tokens, room for {room}") from None
            return ready.embeds
        raise AssertionError("the package no longer generates through its talker")

    def _decode(self, frames: Any) -> Pcm:
        import torch

        if self._fast_decoder and len(frames) <= self._fast_decoder.size:
            audio: Pcm = self._fast_decoder(frames)
            return audio
        codes = frames if isinstance(frames, torch.Tensor) else torch.stack(list(frames))
        [audio], rate = self._tts.model.speech_tokenizer.decode([{"audio_codes": codes}])
        assert rate == SAMPLE_RATE
        return np.asarray(audio, dtype=np.float32)
