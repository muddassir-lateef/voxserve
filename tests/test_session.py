"""The conversation logic, with fake models."""

import asyncio
from collections.abc import AsyncGenerator, Mapping
from typing import Any

import numpy as np
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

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
from voxserve.config import SessionConfig
from voxserve.demo import SCENARIOS
from voxserve.session import CallSession
from voxserve.telemetry import Carrier, Served, ServedBy, TurnTrace
from voxserve.vad import WINDOW, VadState

BY = ServedBy("fake", "model", "r1", batch_size=2, concurrency=3)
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

    async def detect_speech(
        self, audio: Pcm, state: VadState
    ) -> Served[tuple[list[float], VadState]]:
        return Served(([float(w.max()) for w in audio.reshape(-1, WINDOW)], state), BY)

    async def transcribe(self, req: AsrRequest, trace: Carrier) -> Served[AsrChunk]:
        assert isinstance(req.audio, np.ndarray)
        self.utterances.append(req.audio)
        return Served(AsrChunk(f"Satz {len(self.utterances)}", is_final=True), BY)

    async def generate(self, req: LlmRequest, trace: Carrier) -> AsyncGenerator[Served[LlmChunk]]:
        self.requests.append(req)
        for chunk in self.replies.pop(0):
            await asyncio.sleep(0)
            yield Served(chunk, BY)

    async def synthesise(self, req: TtsRequest, trace: Carrier) -> AsyncGenerator[Served[TtsChunk]]:
        self.speaking += 1
        try:
            for i in range(self.tts_chunks):
                await asyncio.sleep(0.001)
                last = i == self.tts_chunks - 1
                audio = np.ones(10, dtype=np.float32)
                yield Served(TtsChunk(audio, 24_000, is_final=last), BY)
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
    call, caller, _ = traced_call(models)
    return call, caller


def traced_call(
    models: FakeModels, cfg: SessionConfig | None = None
) -> tuple[CallSession, FakeCaller, InMemorySpanExporter]:
    caller, exporter = FakeCaller(), InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")

    def new_trace(turn: int, silence_ms: float) -> TurnTrace:
        return TurnTrace(tracer, ServedBy("ingress", "", "i"), turn, silence_ms)

    call = CallSession(models, caller, SCENARIOS["German"], cfg or CPU.session, CPU.vad, new_trace)
    return call, caller, exporter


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


def test_later_turns_know_what_was_looked_up() -> None:
    """Otherwise the model sees answers without lookups, and starts to invent them."""

    async def scenario() -> None:
        wants = LlmChunk(tool_call=ToolCall("c1", "lookup_parcel", {"tracking_number": "4711"}))
        models = FakeModels([[wants], say("Heute."), say("Gern.")])
        call, _ = new_call(models)
        for _ in range(2):
            await speak(call)
            await call.wait_for_turn()
        _, *history = models.requests[-1].messages
        assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant", "user"]
        assert history[1]["tool_calls"][0]["id"] == history[2]["tool_call_id"] == "c1"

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

        async def stuck(req: TtsRequest, trace: Carrier) -> AsyncGenerator[Served[TtsChunk]]:
            thinking.set()
            await asyncio.sleep(60)
            yield Served(TtsChunk(LOUD, 24_000, is_final=True), BY)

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


def test_a_turn_is_one_trace_with_every_stage() -> None:
    async def scenario() -> None:
        call, _, exporter = traced_call(FakeModels([say("Guten Tag. ", "Ja?")]))
        await speak(call)
        await call.wait_for_turn()
        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert set(spans) == {
            "turn",
            "vad.speech_end",
            "asr.final",
            "llm.first_token",
            "llm.complete",
            "tts.first_audio",
            "tts.complete",
            "playback.start",
        }
        turn = spans["turn"]
        assert turn.attributes is not None
        assert turn.attributes["outcome"] == "complete"
        assert turn.attributes["first_partial_supported"] is False
        for name, span in spans.items():
            assert span.attributes is not None
            for key in ("backend", "model_id", "replica_id", "batch_size", "concurrency"):
                assert key in span.attributes, (name, key)
            if span is not turn:
                assert span.parent and turn.context
                assert span.parent.span_id == turn.context.span_id
        wait = spans["vad.speech_end"]
        assert wait.end_time and wait.start_time and spans["playback.start"].start_time
        assert (wait.end_time - wait.start_time) / 1e6 >= CPU.vad.min_silence_ms
        # The headline metric starts where that wait ends.
        assert abs(spans["playback.start"].start_time - wait.end_time) < 50e6

    asyncio.run(scenario())


def test_an_interrupted_turn_is_traced_as_such() -> None:
    async def scenario() -> None:
        models = FakeModels([say("Erstens.")], tts_chunks=100_000)
        call, caller, exporter = traced_call(models)
        await speak(call)
        await caller.first_audio.wait()
        await call.feed(LOUD)
        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert (spans["turn"].attributes or {})["outcome"] == "barge_in"
        assert "barge_in" in spans
        assert "tts.complete" not in spans

    asyncio.run(scenario())


def test_partials_arrive_while_the_caller_speaks_and_never_delay_the_answer() -> None:
    async def scenario() -> None:
        models = FakeModels([say("Guten Tag.")])
        transcribe, stuck = models.transcribe, asyncio.Event()
        partials: list[int] = []

        async def hearing(req: AsrRequest, trace: Carrier) -> Served[AsrChunk]:
            if not req.partial:
                return await transcribe(req, trace)
            assert not trace, "no turn exists yet"
            partials.append(len(req.audio))
            if len(partials) > 1:
                await stuck.wait()  # a slow partial must not hold up the turn
            return Served(AsrChunk("Guten", is_final=True), BY)

        models.transcribe = hearing  # type: ignore[method-assign]
        cfg = CPU.session.model_copy(update={"partial_every_ms": 100})
        call, _, exporter = traced_call(models, cfg)
        for _ in range(8):
            await call.feed(LOUD)
            await asyncio.sleep(0.005)
        await call.feed(QUIET)
        async with asyncio.timeout(2):
            await call.wait_for_turn()

        assert len(partials) == 2, "one at a time"
        assert partials[1] > partials[0], "each has all the audio so far"
        assert len(models.utterances) == 1
        spans = {s.name: s for s in exporter.get_finished_spans()}
        first, turn = spans["asr.first_partial"], spans["turn"]
        assert (turn.attributes or {})["first_partial_supported"] is True
        assert first.end_time and first.start_time and spans["asr.final"].start_time
        assert first.start_time < first.end_time < spans["asr.final"].start_time

    asyncio.run(scenario())
