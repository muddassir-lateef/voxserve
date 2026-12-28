"""The vLLM backends with a fake engine. The real one needs a GPU."""

import asyncio
import threading
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from tests.backend_contract import check_close_after_first_chunk, check_ends_with_one_final_chunk
from voxserve.backends import asr_vllm, llm_vllm
from voxserve.backends._loop import LoopThread
from voxserve.backends._vllm import EngineOptions, Piece
from voxserve.backends.builtin import default_registry
from voxserve.backends.errors import BackendError
from voxserve.backends.llm_vllm import ToolCallParser, template_messages
from voxserve.backends.registry import BoundBackend
from voxserve.backends.types import AsrRequest, Leg, LlmRequest, ToolCall
from voxserve.config import ModelConfig, load_config
from voxserve.demo import SCENARIOS

CONFIGS = Path(__file__).parents[1] / "configs"
CALL = (
    "<tool_call>\n<function=lookup_parcel>\n<parameter=tracking_number>\n4711\n</parameter>\n"
    "</function>\n</tool_call>"
)


def parse(
    text: str, size: int, tools: Any = SCENARIOS["German"].schemas
) -> tuple[str, list[ToolCall]]:
    """Feed `text` in pieces of `size` characters."""
    parser, said, calls = ToolCallParser(tools), "", list[ToolCall]()
    for i in range(0, len(text), size):
        for item in parser.push(text[i : i + size]):
            if isinstance(item, ToolCall):
                calls.append(item)
            else:
                said += item
    return said + "".join(parser.finish()), calls


@pytest.mark.parametrize("size", [1, 3, 7, 1000])
def test_tool_calls_are_found_however_the_text_is_cut(size: int) -> None:
    said, calls = parse(f"Moment bitte.\n\n{CALL}\n{CALL}", size)
    assert said.strip() == "Moment bitte."
    # The number stays text: the schema says so, though it looks like an integer.
    assert [(c.name, c.arguments) for c in calls] == [
        ("lookup_parcel", {"tracking_number": "4711"})
    ] * 2
    assert calls[0].id != calls[1].id


@pytest.mark.parametrize("size", [1, 1000])
def test_text_that_only_looks_like_a_tag_is_spoken(size: int) -> None:
    assert parse("a < b und <tool_kit>", size) == ("a < b und <tool_kit>", [])
    assert parse("Ende <tool", size) == ("Ende <tool", [])


def test_typed_arguments_follow_the_schema() -> None:
    schema = {"properties": {"n": {"type": "integer"}, "ok": {"type": "boolean"}}}
    tools = [{"type": "function", "function": {"name": "f", "parameters": schema}}]
    body = (
        "<tool_call><function=f><parameter=n>\n3\n</parameter>"
        "<parameter=ok>\n{}\n</parameter></function></tool_call>"
    )
    assert parse(body.format("true"), 5, tools)[1][0].arguments == {"n": 3, "ok": True}
    with pytest.raises(BackendError, match="invalid 'ok'"):
        parse(body.format("vielleicht"), 5, tools)


def test_broken_tool_calls_are_loud() -> None:
    with pytest.raises(BackendError, match="did not finish"):
        parse(CALL[:-5], 4)
    with pytest.raises(BackendError, match="malformed"):
        parse("<tool_call>lookup_parcel(4711)</tool_call>", 4)


def test_the_template_gets_arguments_as_objects() -> None:
    call = {"id": "1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
    original = {"role": "assistant", "content": "", "tool_calls": [call]}
    [message] = template_messages([original])
    assert message["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    assert call["function"] == {"name": "f", "arguments": '{"a": 1}'}, "the history is unchanged"


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        assert "<|im_start|>system\n<|im_end|>" in text and text.endswith(
            "language German<asr_text>"
        )
        return [1]

    def apply_chat_template(self, messages: Any, **kwargs: Any) -> list[int]:
        assert kwargs["enable_thinking"] is False
        return [1]


class FakeEngine:
    last: "FakeEngine"

    def __init__(self, cfg: ModelConfig, opts: EngineOptions, **engine_args: Any) -> None:
        self.tokenizer = FakeTokenizer()
        self.pieces = [Piece("Guten ", None, 2), Piece("Tag", "stop", 1)]
        self.active = 0
        self.most = 0
        FakeEngine.last = self

    async def generate(
        self, prompt: Mapping[str, Any], *, max_tokens: int, temperature: float
    ) -> AsyncGenerator[Piece]:
        self.active += 1
        self.most = max(self.most, self.active)
        try:
            for piece in self.pieces:
                await asyncio.sleep(0)
                yield piece
        finally:
            self.active -= 1

    def shutdown(self) -> None: ...


def started(leg: Leg, monkeypatch: pytest.MonkeyPatch) -> BoundBackend[Any, Any]:
    monkeypatch.setattr(asr_vllm if leg is Leg.ASR else llm_vllm, "Engine", FakeEngine)
    cfg = load_config(CONFIGS / "gpu.yaml")
    backend = default_registry().create(leg, (cfg.asr if leg is Leg.ASR else cfg.llm).model)
    backend.start()
    return backend


AUDIO = np.zeros(1600, dtype=np.float32)
SPOKEN = AsrRequest(AUDIO, 16_000, "German")
ASKED = LlmRequest(({"role": "user", "content": "Hallo"},), SCENARIOS["German"].schemas)


def test_both_backends_keep_the_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        for leg, request in ((Leg.ASR, SPOKEN), (Leg.LLM, ASKED)):
            backend = started(leg, monkeypatch)
            await check_ends_with_one_final_chunk(backend, request)
            await check_close_after_first_chunk(backend, request)
            assert FakeEngine.last.active == 0

    # Ray Serve constructs replicas inside a running loop, so warm-up must work there.
    asyncio.run(scenario())


def test_partials_and_batches_share_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = started(Leg.ASR, monkeypatch)
    partial = AsrRequest(AUDIO, 16_000, "German", partial=True)
    chunks = asyncio.run(backend.infer_batch([SPOKEN, partial, SPOKEN]))
    assert [c.text for c in chunks] == ["Guten Tag"] * 3
    assert FakeEngine.last.most == 3


def test_a_cut_off_reply_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = started(Leg.LLM, monkeypatch)
    FakeEngine.last.pieces = [Piece("Gut", None, 1)]

    async def run() -> None:
        async for _ in backend.infer(ASKED):
            pass

    with pytest.raises(BackendError, match="ended the reply early"):
        asyncio.run(run())


def test_every_engine_must_state_its_memory_share() -> None:
    with pytest.raises(ValidationError, match="gpu_memory_utilization"):
        EngineOptions.model_validate({"max_model_len": 1024})


@pytest.mark.parametrize("name", ["gpu", "gpu-2b", "gpu-scale-1", "gpu-scale-2", "gpu-scale-auto"])
def test_gpu_configs_leave_room_for_the_tts(name: str) -> None:
    cfg = load_config(CONFIGS / f"{name}.yaml")
    engines = sum(d.model.options["gpu_memory_utilization"] for d in (cfg.asr, cfg.llm))
    # Per copy of the TTS: 4.5 GB of weights, its cache, and CUDA itself. Measured with
    # one caller on an A5000: 4.1 GiB, so the scaling configs are a tight fit.
    copies = cfg.tts.scaling.max_replicas
    assert (1 - engines) * 24 >= (6 if copies == 1 else 4.4 * copies)
    assert (
        sum(d.scaling.num_gpus * d.scaling.max_replicas for d in (cfg.asr, cfg.llm, cfg.tts)) <= 1
    )


def test_loop_thread_streams_and_passes_errors_on() -> None:
    loop = LoopThread()
    here = threading.get_ident()

    async def work() -> AsyncGenerator[int]:
        assert threading.get_ident() != here
        yield 1
        raise ValueError("boom")

    async def scenario() -> list[int]:
        out = []
        async for item in loop.stream(work):
            out.append(item)
        return out

    with pytest.raises(ValueError, match="boom"):
        asyncio.run(scenario())
    loop.close()


def test_loop_thread_waits_for_cleanup_when_closed() -> None:
    loop = LoopThread()
    log: list[str] = []

    async def work() -> AsyncGenerator[int]:
        try:
            while True:
                yield 1
                await asyncio.sleep(0.001)
        finally:
            await asyncio.sleep(0.02)  # as an abort message to the engine would
            log.append("aborted")

    async def scenario() -> None:
        stream = loop.stream(work)
        await anext(stream)
        await stream.aclose()
        log.append("closed")

        async def consume() -> None:
            async for _ in loop.stream(work):
                pass

        # Cancelled at once, perhaps before the engine has even seen it.
        task = asyncio.create_task(consume())
        await asyncio.sleep(0)
        task.cancel()
        async with asyncio.timeout(2):
            await asyncio.wait([task])

    asyncio.run(scenario())
    assert log[:2] == ["aborted", "closed"]
    loop.close()


@pytest.mark.parametrize("name", ["gpu.yaml", "gpu-2b.yaml"])
def test_ray_lets_enough_sentences_through_to_fill_the_tts(name: str) -> None:
    """Ray queues requests above its own limit, so the batch would never fill."""
    tts = load_config(CONFIGS / name).tts
    assert tts.scaling.max_ongoing_requests >= tts.model.options["max_parallel"]


def test_the_load_config_differs_only_in_partial_transcripts_and_the_speech_limit() -> None:
    demo, load = (load_config(CONFIGS / f"{n}.yaml").model_dump() for n in ("gpu", "gpu-load"))
    assert load["session"].pop("partial_every_ms") is None
    demo["session"].pop("partial_every_ms")
    limits = [cfg["tts"]["model"]["options"].pop("max_parallel") for cfg in (demo, load)]
    assert limits == [8, 16]  # the best one, and the one the published sweep ran with
    assert demo == load


def test_the_scaling_configs_differ_only_in_copies_of_the_tts() -> None:
    one, two, auto = (load_config(CONFIGS / f"gpu-scale-{n}.yaml") for n in ("1", "2", "auto"))
    for cfg in (two, auto):
        assert (cfg.session, cfg.vad, cfg.asr, cfg.llm) == (one.session, one.vad, one.asr, one.llm)
        assert cfg.tts.model.options | {"max_parallel": 16} == one.tts.model.options
        assert cfg.tts.scaling.max_replicas * cfg.tts.model.options["max_parallel"] == 16
    assert (two.tts.scaling.min_replicas, auto.tts.scaling.min_replicas) == (2, 1)
