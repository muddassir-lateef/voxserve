"""The conversation logic, with fake models."""

import asyncio
from collections.abc import AsyncGenerator, Mapping
from typing import Any

import numpy as np

from tests.helpers import CPU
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
from voxserve.demo import PARCEL_STATUS
from voxserve.session import CallSession
from voxserve.vad import WINDOW, VadState

LOUD: Pcm = np.ones(WINDOW * 24, dtype=np.float32)
QUIET: Pcm = np.zeros(WINDOW * 24, dtype=np.float32)


class FakeModels:
    """Speech is any non-zero audio. Replies are scripted, one list per LLM call."""

    def __init__(self, replies: list[list[LlmChunk]], tts_chunks: int = 2) -> None:
        self.replies = replies
        self.tts_chunks = tts_chunks
        self.requests: list[LlmRequest] = []
        self.utterances: list[Pcm] = []
        self.speaking = 0

    async def detect_speech(self, audio: Pcm, state: VadState) -> tuple[list[float], VadState]:
        return [float(w.max()) for w in audio.reshape(-1, WINDOW)], state

    async def transcribe(self, req: AsrRequest) -> AsrChunk:
        assert isinstance(req.audio, np.ndarray)
        self.utterances.append(req.audio)
        return AsrChunk(f"Satz {len(self.utterances)}", is_final=True)

    async def generate(self, req: LlmRequest) -> AsyncGenerator[LlmChunk]:
        self.requests.append(req)
        for chunk in self.replies.pop(0):
            await asyncio.sleep(0)
            yield chunk

    async def synthesise(self, req: TtsRequest) -> AsyncGenerator[TtsChunk]:
        self.speaking += 1
        try:
            for i in range(self.tts_chunks):
                await asyncio.sleep(0.001)
                last = i == self.tts_chunks - 1
                yield TtsChunk(np.ones(10, dtype=np.float32), 24_000, is_final=last)
        finally:
            self.speaking -= 1


class FakeCaller:
    def __init__(self) -> None:
        self.events: list[Mapping[str, Any]] = []
        self.chunks = 0
        self.first_audio = asyncio.Event()

    async def send_audio(self, chunk: TtsChunk) -> None:
        self.chunks += 1
        self.first_audio.set()

    async def send_event(self, event: Mapping[str, Any]) -> None:
        self.events.append(event)

    @property
    def names(self) -> list[str]:
        return [e.get("name", e["type"]) for e in self.events]


def say(*texts: str) -> list[LlmChunk]:
    return [*(LlmChunk(text=t) for t in texts), LlmChunk(is_final=True)]


def new_call(models: FakeModels) -> tuple[CallSession, FakeCaller]:
    caller = FakeCaller()
    return CallSession(models, caller, PARCEL_STATUS, CPU.session, CPU.vad), caller


async def speak(call: CallSession) -> None:
    for audio in (LOUD, QUIET):
        for part in np.array_split(audio, 7):  # sizes that do not match VAD windows
            await call.feed(part)


def test_a_full_turn_speaks_before_the_reply_is_complete() -> None:
    async def scenario() -> None:
        models = FakeModels([say("Guten Tag. ", "Wie lautet ", "die Nummer?")])
        call, caller = new_call(models)
        await speak(call)
        await call.wait_for_turn()
        order = [n for n in caller.names if n not in ("reply", "clear")]
        assert order[:3] == ["vad.speech_end", "asr.final", "llm.first_token"]
        assert order.index("tts.first_audio") < order.index("playback.start")
        assert order[-1] == "turn.complete"
        assert caller.chunks == 4
        assert [m["content"] for m in call.history] == [
            "Satz 1",
            "Guten Tag. Wie lautet die Nummer?",
        ]
        # The utterance includes the audio from before speech was confirmed.
        assert np.count_nonzero(models.utterances[0]) == len(LOUD)

    asyncio.run(scenario())


def test_tool_results_go_back_to_the_model() -> None:
    async def scenario() -> None:
        wants = ToolCall("c1", "lookup_parcel", {"tracking_number": "47 11"})
        models = FakeModels([[LlmChunk(tool_call=wants), LlmChunk(is_final=True)], say("Heute.")])
        call, caller = new_call(models)
        await speak(call)
        await call.wait_for_turn()
        assistant, result = models.requests[1].messages[-2:]
        assert assistant["tool_calls"][0]["id"] == result["tool_call_id"] == "c1"
        assert "in Zustellung" in result["content"]
        assert "tool" in caller.names

    asyncio.run(scenario())


def test_an_endless_tool_loop_is_cut_off() -> None:
    async def scenario() -> None:
        wants = LlmChunk(tool_call=ToolCall("c", "nonsense", {}))
        models = FakeModels([[wants]] * 3 + [say("Das klappt leider nicht.")])
        call, _ = new_call(models)
        await speak(call)
        await call.wait_for_turn()
        assert [bool(r.tools) for r in models.requests] == [True, True, True, False]
        assert call.history[-1]["content"] == "Das klappt leider nicht."

    asyncio.run(scenario())


def test_barge_in_stops_speech_and_forgets_the_unsaid() -> None:
    async def scenario() -> None:
        models = FakeModels([say("Erstens. ", "Zweitens."), say("Gut.")], tts_chunks=100_000)
        call, caller = new_call(models)
        await speak(call)
        await caller.first_audio.wait()
        assert models.speaking == 1
        await call.feed(LOUD)
        assert models.speaking == 0
        assert "barge_in" in caller.names
        assert "turn.complete" not in caller.names
        assert call.history[-1] == {"role": "assistant", "content": "Erstens."}

        models.tts_chunks = 1
        await call.feed(QUIET)
        await call.wait_for_turn()
        assert call.history[-1]["content"] == "Gut."

    asyncio.run(scenario())


def test_a_pause_before_the_reply_does_not_lose_speech() -> None:
    async def scenario() -> None:
        models = FakeModels([say("Nie gesprochen."), say("Ja.")])
        call, caller = new_call(models)
        thinking = asyncio.Event()

        async def stuck(req: TtsRequest) -> AsyncGenerator[TtsChunk]:
            thinking.set()
            await asyncio.sleep(60)
            yield TtsChunk(LOUD, 24_000, is_final=True)

        normal, models.synthesise = models.synthesise, stuck  # type: ignore[method-assign]
        await speak(call)
        await thinking.wait()  # the reply exists, but the caller has heard none of it
        models.synthesise = normal  # type: ignore[method-assign]
        await speak(call)
        await call.wait_for_turn()
        assert "turn.resumed" in caller.names
        assert "barge_in" not in caller.names
        assert np.count_nonzero(models.utterances[1]) == 2 * len(LOUD)
        assert [m["content"] for m in call.history] == ["Satz 2", "Ja."]

    asyncio.run(scenario())


def test_a_failed_turn_is_reported_and_the_call_goes_on() -> None:
    async def scenario() -> None:
        models = FakeModels([])  # the first LLM call raises IndexError
        call, caller = new_call(models)
        await speak(call)
        await call.wait_for_turn()
        assert caller.names[-1] == "error"
        models.replies.append(say("Wieder da."))
        await speak(call)
        await call.wait_for_turn()
        assert caller.names[-1] == "turn.complete"

    asyncio.run(scenario())
