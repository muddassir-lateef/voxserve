"""The backend contract, run against real models.

Not run in CI: this needs weights and one environment per runtime. Each test
skips when its runtime is missing, so run the file once per environment:

    pytest -m model
"""

import asyncio
import time
from collections.abc import Iterator
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.backend_contract import check_close_after_first_chunk, check_ends_with_one_final_chunk
from voxserve.backends.builtin import default_registry
from voxserve.backends.registry import BoundBackend
from voxserve.backends.types import AsrRequest, Feature, Leg, Pcm, TtsRequest
from voxserve.config import ModelConfig, load_config

pytestmark = pytest.mark.model

CONFIGS = Path(__file__).parent.parent / "configs"

TEXT = "Guten Tag, ich möchte wissen, wo mein Paket ist."
RUNTIME = {
    (Leg.ASR, "onnx"): "onnxruntime",
    (Leg.ASR, "transformers"): "transformers.models.qwen3_asr",
    (Leg.TTS, "onnx"): "onnxruntime",
    (Leg.TTS, "transformers"): "qwen_tts",
}
MODELS = {
    (Leg.ASR, "onnx"): (
        "OpenVoiceOS/qwen3-asr-0.6b-onnx",
        "05ac7b041a8e2acbfe8ffc895664ced67a2a4c58",
    ),
    (Leg.ASR, "transformers"): (
        "Qwen/Qwen3-ASR-0.6B-hf",
        "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c",
    ),
    (Leg.TTS, "onnx"): (
        "iNdioNicarao/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX",
        "a88e93c326a641dc6b73870db065ebdfd8ee970c",
    ),
    (Leg.TTS, "transformers"): (
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "85e237c12c027371202489a0ec509ded67b5e4b5",
    ),
}


def installed(module: str) -> bool:
    try:
        return find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def start(leg: Leg, name: str, *requires: Feature) -> BoundBackend[Any, Any]:
    if not installed(RUNTIME[leg, name]):
        pytest.skip(f"{RUNTIME[leg, name]} is not installed in this environment")
    model_id, revision = MODELS[leg, name]
    cfg = ModelConfig(
        backend=name, model_id=model_id, revision=revision, requires=frozenset(requires)
    )
    backend = default_registry().create(leg, cfg)
    backend.start()
    return backend


@pytest.fixture(scope="module", params=["onnx", "transformers"])
def asr(request: pytest.FixtureRequest) -> Iterator[BoundBackend[Any, Any]]:
    needs = [Feature.TIMESTAMPS] if request.param == "transformers" else []
    backend = start(Leg.ASR, request.param, *needs)
    yield backend
    backend.stop()


@pytest.fixture(scope="module", params=["onnx", "transformers"])
def tts(request: pytest.FixtureRequest) -> Iterator[BoundBackend[Any, Any]]:
    backend = start(Leg.TTS, request.param)
    yield backend
    backend.stop()


@pytest.fixture(scope="module")
def speech(pytestconfig: pytest.Config) -> Pcm:
    """16 kHz German speech of TEXT, made by the TTS leg."""
    path = pytestconfig.rootpath / "runs" / "speech_16k.npy"
    if not path.exists():
        pytest.skip("run the TTS tests first; they write runs/speech_16k.npy")
    audio: Pcm = np.load(path)
    return audio


def words(text: str) -> list[str]:
    return "".join(c for c in text.lower() if c.isalnum() or c == " ").split()


async def cancel_midway(backend: BoundBackend[Any, Any], req: Any, after_s: float) -> float:
    """Interrupt before the first chunk. Returns seconds until the model was idle."""
    stream = backend.infer(req)
    task = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(after_s)
    assert not task.done(), "finished before it could be interrupted"
    began = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return time.perf_counter() - began


def test_tts(tts: BoundBackend[Any, Any], pytestconfig: pytest.Config) -> None:
    req = TtsRequest(TEXT, "German", "Vivian")
    asyncio.run(check_ends_with_one_final_chunk(tts, req))

    async def whole() -> Any:
        return [c async for c in tts.infer(req)][-1]

    chunk = asyncio.run(whole())
    seconds = len(chunk.audio) / chunk.sample_rate
    assert 1.5 < seconds < 8
    assert 0.02 < np.abs(chunk.audio).max() <= 1.5
    # 24 kHz to 16 kHz by linear interpolation: crude, but enough to transcribe.
    at = np.arange(int(seconds * 16_000)) / 16_000
    speech = np.interp(at, np.arange(len(chunk.audio)) / chunk.sample_rate, chunk.audio)
    out = pytestconfig.rootpath / "runs"
    out.mkdir(exist_ok=True)
    np.save(out / "speech_16k.npy", speech.astype(np.float32))


def test_tts_cancel(tts: BoundBackend[Any, Any]) -> None:
    took = asyncio.run(cancel_midway(tts, TtsRequest(TEXT, "German", "Vivian"), 1.0))
    print(f"{tts.name} TTS idle {took * 1000:.0f} ms after cancel")
    assert took < 2


def test_tts_streaming_matches_whole_utterance(tts: BoundBackend[Any, Any]) -> None:
    if not tts.capabilities.supports({Feature.STREAMING}):
        pytest.skip(f"{tts.name} does not stream")

    async def run(stream: bool) -> tuple[list[Any], float]:
        if tts.name == "transformers":  # samples from torch's global generator
            import torch

            torch.manual_seed(0)
        began, first, chunks = time.perf_counter(), 0.0, []
        async for chunk in tts.infer(TtsRequest(TEXT, "German", "Vivian", stream=stream)):
            first = first or time.perf_counter() - began
            chunks.append(chunk)
        return chunks, first

    streamed, first_streamed = asyncio.run(run(True))
    whole, first_whole = asyncio.run(run(False))
    print(f"first audio: streamed {first_streamed:.2f} s, whole {first_whole:.2f} s")
    joined = np.concatenate([c.audio for c in streamed])
    assert len(streamed) > 2
    assert len(joined) == len(whole[-1].audio)
    similarity = float(np.corrcoef(joined, whole[-1].audio)[0, 1])
    print(f"waveform correlation {similarity:.4f}")
    assert similarity > 0.98
    asyncio.run(check_close_after_first_chunk(tts, TtsRequest(TEXT, "German", "Vivian", True)))


def test_the_fast_loop_makes_the_same_codes() -> None:
    """Needs a GPU: rounding differs between runs on some CPUs."""
    if not installed("qwen_tts"):
        pytest.skip("qwen-tts is not installed in this environment")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from voxserve.backends._qwen_tts_fast import speed_up
    from voxserve.backends.tts_transformers import TransformersTts

    model = load_config(CONFIGS / "gpu.yaml").tts.model
    options = {**model.options, "dtype": "float32", "compiled": False}
    backend = TransformersTts()
    backend.load(model.model_copy(update={"options": options}))

    def codes(seed: int) -> Any:
        torch.manual_seed(seed)
        return backend._generate([TtsRequest(TEXT, "German", "Vivian")])[0]

    expected = [codes(seed) for seed in range(3)]
    speed_up(backend._tts.model.talker, max_parallel=1)
    for seed, package in enumerate(expected):
        fast = codes(seed)
        equal = package.shape == fast.shape and bool((package == fast).all())
        print(f"seed {seed}: {len(package)} and {len(fast)} frames, identical: {equal}")
        assert equal


def test_asr(asr: BoundBackend[Any, Any], speech: Pcm) -> None:
    req = AsrRequest(speech, 16_000, "German")
    asyncio.run(check_ends_with_one_final_chunk(asr, req))

    async def text() -> str:
        return str([c async for c in asr.infer(req)][-1].text)

    heard = asyncio.run(text())
    print(f"{asr.name}: {heard}")
    assert words(heard) == words(TEXT)


def test_asr_cancel(asr: BoundBackend[Any, Any], speech: Pcm) -> None:
    req = AsrRequest(np.tile(speech, 3), 16_000, "German")
    took = asyncio.run(cancel_midway(asr, req, 0.5))
    print(f"{asr.name} ASR idle {took * 1000:.0f} ms after cancel")


def test_asr_batch_and_timestamps(asr: BoundBackend[Any, Any], speech: Pcm) -> None:
    if not asr.capabilities.supports({Feature.BATCHING, Feature.TIMESTAMPS}):
        pytest.skip(f"{asr.name} has neither")
    req = AsrRequest(speech, 16_000, "German", timestamps=True)
    out = asyncio.run(asr.infer_batch([req, req]))
    assert len(out) == 2
    for chunk in out:
        assert [w for word in chunk.words for w in words(word.text)] == words(TEXT)
        starts = [w.start_s for w in chunk.words]
        assert starts == sorted(starts)
        assert chunk.words[-1].end_s <= len(speech) / 16_000 + 0.1


def test_log_mel_matches_whisper() -> None:
    if not installed("transformers"):
        pytest.skip("transformers is not installed in this environment")
    from transformers import WhisperFeatureExtractor

    from voxserve.backends.asr_onnx import log_mel, mel_filters

    audio = np.random.default_rng(0).normal(0, 0.1, 16_000 * 2).astype(np.float32)
    reference = WhisperFeatureExtractor(feature_size=128)(
        audio, sampling_rate=16_000, return_tensors="np"
    )["input_features"][0]
    ours = log_mel(audio, mel_filters(128), 200)
    np.testing.assert_allclose(ours, reference[:, :200], atol=1e-3)
