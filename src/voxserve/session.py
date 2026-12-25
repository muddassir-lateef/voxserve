"""One phone call: listen, take turns, and stop talking when interrupted.

This module knows nothing about Ray. `Models` is whatever can run the models,
so the conversation logic is tested with fakes.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Mapping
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
from voxserve.vad import SAMPLE_RATE, WINDOW, Endpointer, VadEvent, VadState

log = logging.getLogger(__name__)

VAD_BLOCK = 3 * WINDOW
"""Audio sent per VAD call (96 ms): fewer calls, for a little detection delay."""
MAX_TOOL_ROUNDS = 3


class Models(Protocol):
    async def detect_speech(self, audio: Pcm, state: VadState) -> tuple[list[float], VadState]: ...
    async def transcribe(self, req: AsrRequest) -> AsrChunk: ...
    def generate(self, req: LlmRequest) -> AsyncGenerator[LlmChunk]: ...
    def synthesise(self, req: TtsRequest) -> AsyncGenerator[TtsChunk]: ...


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
    ) -> None:
        self._models = models
        self._caller = caller
        self._scenario = scenario
        self._cfg = session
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
        self._turn_began = 0.0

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
        await self._stop_turn()

    async def _listen(self, block: Pcm) -> None:
        scores, self._vad_state = await self._models.detect_speech(block, self._vad_state)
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

    async def _on_speech_start(self) -> None:
        # Always tell the client to drop queued audio: a reply can be fully sent
        # and still be playing.
        await self._caller.send_event({"type": "clear"})
        began = time.perf_counter()
        if await self._stop_turn():
            name = "turn.resumed" if len(self._unanswered) else "barge_in"
            await self._event(name, cancel_ms=1000 * (time.perf_counter() - began))

    async def _on_speech_end(self, utterance: Pcm) -> None:
        await self._stop_turn()
        if len(self._unanswered):
            del self._history[self._history_before :]
            utterance = np.concatenate([self._unanswered, utterance])
        self._unanswered = utterance
        self._history_before = len(self._history)
        self._turn_id += 1
        self._turn_began = time.perf_counter()
        await self._event("vad.speech_end", speech_s=len(utterance) / SAMPLE_RATE)
        self._turn = asyncio.create_task(self._take_turn(utterance))

    async def _stop_turn(self) -> bool:
        """Cancel the running reply. Returns once its model calls are cancelled."""
        turn, self._turn = self._turn, None
        if turn is None or turn.done():
            return False
        turn.cancel()
        await asyncio.wait([turn])
        return True

    async def _take_turn(self, utterance: Pcm) -> None:
        try:
            request = AsrRequest(utterance, SAMPLE_RATE, self._cfg.language)
            heard = (await self._models.transcribe(request)).text.strip()
            await self._event("asr.final", text=heard)
            if heard:
                self._history.append({"role": "user", "content": heard})
                await self._reply()
            self._unanswered = self._unanswered[:0]
            await self._event("turn.complete")
        except Exception as exc:
            log.exception("turn %d failed", self._turn_id)
            self._unanswered = self._unanswered[:0]
            await self._event("error", message=f"{type(exc).__name__}: {exc}")

    async def _reply(self) -> None:
        """Generate and speak at the same time, one sentence behind."""
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        spoken: list[str] = []
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self._speak(sentences, spoken))
                tasks.create_task(self._think(sentences))
        except* Exception as group:
            raise group.exceptions[0] from None
        finally:
            # Remember only what was sent as audio. After an interruption, the
            # model must not believe that it said the rest.
            if spoken:
                self._history.append({"role": "assistant", "content": " ".join(spoken)})

    async def _think(self, sentences: asyncio.Queue[str | None]) -> None:
        splitter = SentenceSplitter()
        system = {"role": "system", "content": self._scenario.system_prompt}
        messages = [system, *self._history]
        first = True
        for round_number in range(MAX_TOOL_ROUNDS + 1):
            # The last round gets no tools, so the caller always gets an answer.
            tools = self._scenario.schemas if round_number < MAX_TOOL_ROUNDS else ()
            request = LlmRequest(tuple(messages), tools)
            text, calls = "", list[ToolCall]()
            async with aclosing(self._models.generate(request)) as chunks:
                async for chunk in chunks:
                    if first:
                        first = False
                        await self._event("llm.first_token")
                    if chunk.tool_call:
                        calls.append(chunk.tool_call)
                    text += chunk.text
                    for sentence in splitter.push(chunk.text):
                        sentences.put_nowait(sentence)
            for sentence in splitter.flush():
                sentences.put_nowait(sentence)
            if not calls:
                break
            messages.append(_assistant_message(text, calls))
            for call in calls:
                messages.append(await self._run_tool(call))
        await self._event("llm.complete")
        sentences.put_nowait(None)

    async def _run_tool(self, call: ToolCall) -> Mapping[str, Any]:
        tool = self._scenario.tools.get(call.name)
        if tool is None:
            result = json.dumps({"fehler": f"unbekannte Funktion {call.name}"})
        else:
            result = await tool(call.arguments)
        await self._event("tool", name=call.name, arguments=dict(call.arguments), result=result)
        return {"role": "tool", "tool_call_id": call.id, "content": result}

    async def _speak(self, sentences: asyncio.Queue[str | None], spoken: list[str]) -> None:
        started = False
        while (sentence := await sentences.get()) is not None:
            await self._event("reply", text=sentence)
            request = TtsRequest(
                sentence, self._cfg.language, self._cfg.voice, stream=self._cfg.stream_speech
            )
            counted = False
            async with aclosing(self._models.synthesise(request)) as chunks:
                async for chunk in chunks:
                    if not len(chunk.audio):
                        continue
                    if not started:
                        await self._event("tts.first_audio")
                    self._unanswered = self._unanswered[:0]
                    await self._caller.send_audio(chunk)
                    if not started:
                        started = True
                        await self._event("playback.start")
                    if not counted:
                        counted = True
                        spoken.append(sentence)
        await self._event("tts.complete")

    async def _event(self, name: str, /, **details: Any) -> None:
        elapsed = 1000 * (time.perf_counter() - self._turn_began) if self._turn_id else 0.0
        await self._caller.send_event(
            {"type": "event", "name": name, "turn": self._turn_id, "ms": round(elapsed, 1)}
            | {"details": details}
        )


def _assistant_message(text: str, calls: list[ToolCall]) -> Mapping[str, Any]:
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
