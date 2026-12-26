"""One phone call: listen, take turns, and stop talking when interrupted.

This module knows nothing about Ray. `Models` is whatever can run the models,
so the conversation logic is tested with fakes.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing
from typing import Any, Protocol

import numpy as np

from voxserve.backends.types import (
    AsrChunk,
    AsrRequest,
    LlmChunk,
    LlmRequest,
    Pcm,
    ToolCall,
    TtsChunk,
    TtsRequest,
)
from voxserve.config import SessionConfig, VadConfig
from voxserve.demo import Scenario
from voxserve.sentences import SentenceSplitter
from voxserve.telemetry import Carrier, Served, ServedBy, TurnTrace
from voxserve.vad import SAMPLE_RATE, WINDOW, Endpointer, VadEvent, VadState

log = logging.getLogger(__name__)

VAD_BLOCK = 3 * WINDOW
"""Audio sent per VAD call (96 ms): fewer calls, for a little detection delay."""
MAX_TOOL_ROUNDS = 3

type _Sentences = asyncio.Queue[tuple[str, int] | None]
"""Sentences to speak with the time each was ready, then `None`."""


class Models(Protocol):
    async def detect_speech(
        self, audio: Pcm, state: VadState
    ) -> Served[tuple[list[float], VadState]]: ...
    async def transcribe(self, req: AsrRequest, trace: Carrier) -> Served[AsrChunk]: ...
    def generate(self, req: LlmRequest, trace: Carrier) -> AsyncGenerator[Served[LlmChunk]]: ...
    def synthesise(self, req: TtsRequest, trace: Carrier) -> AsyncGenerator[Served[TtsChunk]]: ...


class Caller(Protocol):
    """The other end of the line."""

    async def send_audio(self, chunk: TtsChunk) -> None: ...
    async def send_event(self, event: Mapping[str, Any]) -> None: ...


class CallSession:
    def __init__(
        self,
        models: Models,
        caller: Caller,
        scenario: Scenario,
        session: SessionConfig,
        vad: VadConfig,
        new_trace: Callable[[int, float], TurnTrace],
    ) -> None:
        """`new_trace` takes the turn number and the silence that ended the speech."""
        self._models = models
        self._caller = caller
        self._scenario = scenario
        self._cfg = session
        self._new_trace = new_trace
        self._silence_ms = float(vad.min_silence_ms)
        self._endpointer = Endpointer(vad)
        self._vad_state = VadState()
        self._pending: Pcm = np.zeros(0, dtype=np.float32)
        self._heard: Pcm = np.zeros(0, dtype=np.float32)
        # Speech is only recognised after `min_speech_ms`, so keep what came before.
        self._pre_roll = int((vad.min_speech_ms + vad.speech_pad_ms) * SAMPLE_RATE / 1000)
        self._history: list[Mapping[str, Any]] = []
        self._turn: asyncio.Task[None] | None = None
        self._turn_id = 0
        # Speech that has not been answered yet, and the history before it. If
        # the caller only paused for breath, the next turn includes it.
        self._unanswered: Pcm = np.zeros(0, dtype=np.float32)
        self._history_before = 0
        self._trace: TurnTrace | None = None
        self._vad_by: ServedBy | None = None
        self._min_speech_ns = vad.min_speech_ms * 1_000_000
        self._partial: asyncio.Task[None] | None = None
        self._partial_samples = 0
        self._speech_began_ns = 0
        self._first_partial: tuple[int, ServedBy] | None = None

    @property
    def history(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self._history)

    async def feed(self, audio: Pcm) -> None:
        """Take 16 kHz audio from the caller, in chunks of any size."""
        self._pending = np.concatenate([self._pending, audio])
        while len(self._pending) >= VAD_BLOCK:
            block, self._pending = self._pending[:VAD_BLOCK], self._pending[VAD_BLOCK:]
            await self._listen(block)

    async def wait_for_turn(self) -> None:
        """Wait until the current reply, if any, has been sent."""
        if self._turn:
            await asyncio.wait([self._turn])

    async def close(self) -> None:
        self._stop_partial()
        await self._stop_turn("hung_up")

    async def _listen(self, block: Pcm) -> None:
        served = await self._models.detect_speech(block, self._vad_state)
        self._vad_by = served.by
        scores, self._vad_state = served.value
        for window, score in zip(block.reshape(-1, WINDOW), scores, strict=True):
            self._heard = np.concatenate([self._heard, window])
            event = self._endpointer.push(score)
            if event is VadEvent.SPEECH_START:
                await self._on_speech_start()
            elif event is VadEvent.SPEECH_END:
                utterance, self._heard = self._heard, np.zeros(0, dtype=np.float32)
                await self._on_speech_end(utterance)
            elif not self._endpointer.speaking:
                self._heard = self._heard[-self._pre_roll :]
        if self._endpointer.speaking:
            self._maybe_transcribe_so_far()

    def _maybe_transcribe_so_far(self) -> None:
        """Ask for a partial transcript, at most one at a time per call."""
        every_ms = self._cfg.partial_every_ms
        if every_ms is None or (self._partial and not self._partial.done()):
            return
        if len(self._heard) - self._partial_samples >= every_ms * SAMPLE_RATE / 1000:
            self._partial_samples = len(self._heard)
            self._partial = asyncio.create_task(self._transcribe_so_far(self._heard))

    async def _transcribe_so_far(self, audio: Pcm) -> None:
        request = AsrRequest(audio, SAMPLE_RATE, self._cfg.language, partial=True)
        try:
            served = await self._models.transcribe(request, {})
        except Exception:
            # Partials are only for display. The final transcript does not need them.
            log.exception("partial transcript failed")
            return
        if text := served.value.text.strip():
            self._first_partial = self._first_partial or (time.time_ns(), served.by)
            await self._event("asr.partial", text=text)

    def _stop_partial(self) -> None:
        if self._partial:
            self._partial.cancel()
        self._partial = None

    async def _on_speech_start(self) -> None:
        self._speech_began_ns = time.time_ns() - self._min_speech_ns
        self._partial_samples, self._first_partial = 0, None
        # Always tell the client to drop queued audio: a reply can be fully sent
        # and still be playing.
        await self._caller.send_event({"type": "clear"})
        began = time.time_ns()
        name = "turn.resumed" if len(self._unanswered) else "barge_in"
        if await self._stop_turn(name):
            await self._event(name, cancel_ms=(time.time_ns() - began) / 1e6)

    async def _on_speech_end(self, utterance: Pcm) -> None:
        self._stop_partial()  # the final transcript needs the model now
        await self._stop_turn("turn.resumed")
        if len(self._unanswered):
            del self._history[self._history_before :]
            utterance = np.concatenate([self._unanswered, utterance])
        self._unanswered = utterance
        self._history_before = len(self._history)
        self._turn_id += 1
        self._trace = trace = self._new_trace(self._turn_id, self._silence_ms)
        assert self._vad_by
        trace.speech_end(self._vad_by)
        trace.set("language", self._cfg.language)
        # Say when partials are off, rather than leaving a gap to guess about.
        trace.set("first_partial_supported", self._cfg.partial_every_ms is not None)
        if self._first_partial:
            at_ns, by = self._first_partial
            trace.stage("asr.first_partial", by, self._speech_began_ns, at_ns)
        await self._event("vad.speech_end", speech_s=len(utterance) / SAMPLE_RATE)
        self._turn = asyncio.create_task(self._take_turn(utterance, trace))

    async def _stop_turn(self, reason: str) -> bool:
        """Cancel the running reply. Returns once its model calls are cancelled.

        The replicas may still be finishing a step. Their own spans show when
        they became idle.
        """
        turn, self._turn = self._turn, None
        if turn is None or turn.done():
            return False
        began = time.time_ns()
        turn.cancel()
        await asyncio.wait([turn])
        if self._trace:
            self._trace.stage(reason, since_ns=began)
            self._trace.finish(reason)
        return True

    async def _take_turn(self, utterance: Pcm, trace: TurnTrace) -> None:
        try:
            request = AsrRequest(utterance, SAMPLE_RATE, self._cfg.language)
            served = await self._models.transcribe(request, trace.carrier)
            heard = served.value.text.strip()
            trace.stage("asr.final", served.by)
            await self._event("asr.final", text=heard)
            if heard:
                self._history.append({"role": "user", "content": heard})
                await self._reply(trace)
            trace.finish("complete")
            self._unanswered = self._unanswered[:0]
            await self._event("turn.complete")
        except Exception as exc:
            log.exception("turn %d failed", self._turn_id)
            trace.finish("error")
            self._unanswered = self._unanswered[:0]
            await self._event("error", message=f"{type(exc).__name__}: {exc}")

    async def _reply(self, trace: TurnTrace) -> None:
        """Generate and speak at the same time, one sentence behind."""
        sentences: _Sentences = asyncio.Queue()
        spoken: list[str] = []
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self._speak(sentences, spoken, trace))
                tasks.create_task(self._think(sentences, trace))
        except* Exception as group:
            raise group.exceptions[0] from None
        finally:
            # Remember only what was sent as audio. After an interruption, the
            # model must not believe that it said the rest.
            if spoken:
                self._history.append({"role": "assistant", "content": " ".join(spoken)})

    async def _think(self, sentences: _Sentences, trace: TurnTrace) -> None:
        began, by = time.time_ns(), None
        splitter = SentenceSplitter(self._cfg.language)
        system = {"role": "system", "content": self._scenario.system_prompt}
        messages = [system, *self._history]
        first = True
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            # The last round gets no tools, so the caller always gets an answer.
            tools = self._scenario.schemas if round_number < MAX_TOOL_ROUNDS else ()
            request = LlmRequest(tuple(messages), tools)
            text, calls = "", list[ToolCall]()
            async with aclosing(self._models.generate(request, trace.carrier)) as chunks:
                async for served in chunks:
                    chunk, by = served.value, served.by
                    if first:
                        first = False
                        trace.stage("llm.first_token", by, since_ns=began)
                        await self._event("llm.first_token")
                    if chunk.tool_call:
                        calls.append(chunk.tool_call)
                    text += chunk.text
                    for sentence in splitter.push(chunk.text):
                        sentences.put_nowait((sentence, time.time_ns()))
            for sentence in splitter.flush():
                sentences.put_nowait((sentence, time.time_ns()))
            if not calls:
                break
            results = [await self._run_tool(call) for call in calls]
            messages += [assistant_message(text, calls), *results]
            # Remember the lookup too. If the model only sees its earlier answers, it
            # learns to answer without looking anything up, and invents a status.
            self._history += [assistant_message("", calls), *results]
        trace.stage("llm.complete", by, since_ns=began)
        await self._event("llm.complete")
        sentences.put_nowait(None)

    async def _run_tool(self, call: ToolCall) -> Mapping[str, Any]:
        tool = self._scenario.tools.get(call.name)
        if tool is None:
            result = json.dumps({"error": f"unknown function {call.name}"})
        else:
            result = await tool(call.arguments)
        await self._event("tool", name=call.name, arguments=dict(call.arguments), result=result)
        return {"role": "tool", "tool_call_id": call.id, "content": result}

    async def _speak(self, sentences: _Sentences, spoken: list[str], trace: TurnTrace) -> None:
        started = False
        began, by = 0, None
        while (item := await sentences.get()) is not None:
            sentence, queued_ns = item
            began = began or queued_ns
            await self._event("reply", text=sentence)
            request = TtsRequest(
                sentence, self._cfg.language, self._cfg.voice, stream=self._cfg.stream_speech
            )
            counted = False
            async with aclosing(self._models.synthesise(request, trace.carrier)) as chunks:
                async for served in chunks:
                    chunk, by = served.value, served.by
                    if not len(chunk.audio):
                        continue
                    if not started:
                        trace.stage("tts.first_audio", by, since_ns=began)
                        await self._event("tts.first_audio")
                    self._unanswered = self._unanswered[:0]
                    await self._caller.send_audio(chunk)
                    if not started:
                        started = True
                        trace.stage("playback.start")
                        await self._event("playback.start")
                    if not counted:
                        counted = True
                        spoken.append(sentence)
        if began:
            trace.stage("tts.complete", by, since_ns=began)
        await self._event("tts.complete")

    async def _event(self, name: str, /, **details: Any) -> None:
        elapsed = (time.time_ns() - self._trace.detected_ns) / 1e6 if self._trace else 0.0
        await self._caller.send_event(
            {"type": "event", "name": name, "turn": self._turn_id, "ms": round(elapsed, 1)}
            | {"details": details}
        )


def assistant_message(text: str, calls: list[ToolCall]) -> Mapping[str, Any]:
    return {
        "role": "assistant",
        "content": text or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(dict(call.arguments), ensure_ascii=False),
                },
            }
            for call in calls
        ],
    }
