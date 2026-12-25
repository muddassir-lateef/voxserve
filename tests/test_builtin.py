"""Built-in backends, checked without their runtimes installed."""

import asyncio
import json
import threading
import time
from collections.abc import Generator
from pathlib import Path

import httpx
import pytest

from voxserve.backends._thread import stream_in_thread
from voxserve.backends.builtin import BUILTIN, default_registry
from voxserve.backends.errors import BackendError, UnsupportedCapability
from voxserve.backends.llm_openai import OpenAiCompatibleLlm
from voxserve.backends.types import Feature, Leg, LlmChunk, LlmRequest, ToolCall
from voxserve.config import ModelConfig, load_config

HOSTED = ModelConfig(
    backend="openai_compatible", model_id="m", options={"reasoning_effort": "none"}
)
REQUEST = LlmRequest(messages=({"role": "user", "content": "Hallo"},))


@pytest.mark.parametrize(("leg", "name"), list(BUILTIN))
def test_every_builtin_reports_capabilities_without_its_runtime(leg: Leg, name: str) -> None:
    assert default_registry().capabilities(leg, name).modes


def test_asr_backends_differ_as_documented() -> None:
    reg = default_registry()
    assert reg.supporting(Leg.ASR, {Feature.STREAMING}) == ["vllm"]
    assert reg.supporting(Leg.ASR, {Feature.TIMESTAMPS}) == ["transformers"]
    assert reg.supporting(Leg.ASR, {Feature.STREAMING, Feature.TIMESTAMPS}) == []


@pytest.mark.parametrize("name", ["cpu", "cpu-batching", "cpu-stub", "gpu", "gpu-2b"])
def test_configs_match_their_backends(name: str) -> None:
    cfg = load_config(Path(__file__).parent.parent / "configs" / f"{name}.yaml")
    reg = default_registry()
    for leg, deployment in ((Leg.ASR, cfg.asr), (Leg.LLM, cfg.llm), (Leg.TTS, cfg.tts)):
        reg.create(leg, deployment.model)


def test_streaming_asr_on_transformers_points_to_vllm() -> None:
    cfg = ModelConfig(
        backend="transformers",
        model_id="m",
        revision="0" * 40,
        requires=frozenset({Feature.STREAMING}),
    )
    with pytest.raises(UnsupportedCapability, match="backends that do: vllm"):
        default_registry().create(Leg.ASR, cfg)


def sse(*deltas: dict[str, object], finish: str | None = "stop") -> bytes:
    choices: list[dict[str, object]] = [{"delta": d} for d in deltas]
    if finish:
        choices.append({"delta": {}, "finish_reason": finish})
    return b"".join(b"data: %s\n\n" % json.dumps({"choices": [c]}).encode() for c in choices)


def ask(monkeypatch: pytest.MonkeyPatch, status: int, content: bytes) -> list[LlmChunk]:
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://llm.test/v1/chat/completions"
        assert json.loads(request.content)["reasoning_effort"] == "none"
        return httpx.Response(status, content=content)

    monkeypatch.setattr(OpenAiCompatibleLlm, "transport", httpx.MockTransport(handler))

    async def run() -> list[LlmChunk]:
        backend = default_registry().create(Leg.LLM, HOSTED)
        backend.start()
        return [chunk async for chunk in backend.infer(REQUEST)]

    return asyncio.run(run())


def test_llm_streams_text(monkeypatch: pytest.MonkeyPatch) -> None:
    out = ask(monkeypatch, 200, sse({"content": "Guten "}, {"content": "Tag"}))
    assert [c.text for c in out] == ["Guten ", "Tag", ""]
    assert [c.is_final for c in out] == [False, False, True]


def test_llm_joins_tool_call_fragments(monkeypatch: pytest.MonkeyPatch) -> None:
    def part(**function: str) -> dict[str, object]:
        return {"tool_calls": [{"index": 0, "id": "c1", "function": function}]}

    body = sse(
        part(name="lookup", arguments='{"nr": '), part(arguments='"4711"}'), finish="tool_calls"
    )
    out = ask(monkeypatch, 200, body)
    assert out[0].tool_call == ToolCall("c1", "lookup", {"nr": "4711"})
    assert out[-1].is_final


def test_llm_failures_are_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(BackendError, match="429: slow down"):
        ask(monkeypatch, 429, b"slow down")
    with pytest.raises(BackendError, match="before the reply was complete"):
        ask(monkeypatch, 200, sse({"content": "Gut"}, finish=None))


def test_llm_needs_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.test/v1")
    with pytest.raises(BackendError, match="set LLM_API_KEY"):
        default_registry().create(Leg.LLM, HOSTED).start()


def test_thread_stream_stops_before_close_returns() -> None:
    ended = threading.Event()

    def work(stop: threading.Event) -> Generator[int]:
        try:
            for i in range(1000):
                time.sleep(0.002)
                yield i
        finally:
            ended.set()

    async def scenario() -> None:
        stream = stream_in_thread(work)
        assert await anext(stream) == 0
        await stream.aclose()
        assert ended.is_set()

    asyncio.run(scenario())


def test_thread_stream_passes_errors_on() -> None:
    def work(stop: threading.Event) -> Generator[int]:
        yield 1
        raise ValueError("boom")

    async def scenario() -> list[int]:
        return [item async for item in stream_in_thread(work)]

    with pytest.raises(ValueError, match="boom"):
        asyncio.run(scenario())
