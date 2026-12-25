import asyncio
from collections.abc import AsyncIterator, Iterable
from typing import Any

import numpy as np
import pytest

from tests.backend_contract import check_close_after_first_chunk, check_ends_with_one_final_chunk
from voxserve.backends.base import Capabilities
from voxserve.backends.errors import (
    BackendContractError,
    BackendError,
    BackendUnavailable,
    UnknownBackend,
    UnsupportedCapability,
)
from voxserve.backends.registry import BoundBackend, Registry
from voxserve.backends.types import AsrRequest, Feature, Leg, Pcm
from voxserve.config import ModelConfig

S, B, T = Feature.STREAMING, Feature.BATCHING, Feature.TIMESTAMPS
SILENCE: Pcm = np.zeros(160, dtype=np.float32)


async def frames(n: int = 3) -> AsyncIterator[Pcm]:
    for _ in range(n):
        yield SILENCE


def whole(timestamps: bool = False) -> AsrRequest:
    return AsrRequest(SILENCE, 16_000, "German", timestamps=timestamps)


def streaming(timestamps: bool = False) -> AsrRequest:
    return AsrRequest(frames(), 16_000, "German", timestamps=timestamps)


def config(backend: str, requires: Iterable[Feature] = (), batch: bool = False) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "backend": backend,
            "model_id": "fake/model",
            "revision": "0" * 40,
            "requires": list(requires),
            "batch": {"max_batch_size": 4, "batch_wait_timeout_s": 0.01} if batch else None,
        }
    )


@pytest.fixture
def registry() -> Registry:
    reg = Registry()
    for name, cls in {
        "stream_or_batch": "StreamOrBatchAsr",
        "batch_timestamps": "BatchTimestampsAsr",
        "basic": "BasicAsr",
        "missing_runtime": "NeedsMissingRuntime",
    }.items():
        reg.register(Leg.ASR, name, f"tests.fakes:{cls}")
    return reg


def started(registry: Registry, name: str) -> BoundBackend[Any, Any]:
    backend = registry.create(Leg.ASR, config(name))
    backend.start()
    return backend


def test_modes_are_combinations_not_independent_flags() -> None:
    caps = Capabilities.of({S}, {B})
    assert caps.supports({S})
    assert caps.supports({B})
    assert not caps.supports({S, B})
    assert "separately but not together" in caps.explain({S, B})
    assert "does not support timestamps" in caps.explain({S, T})


def test_config_is_refused_before_loading_and_names_alternatives(registry: Registry) -> None:
    with pytest.raises(UnsupportedCapability, match="backends that do: stream_or_batch"):
        registry.create(Leg.ASR, config("batch_timestamps", [S]))
    with pytest.raises(UnsupportedCapability, match="no registered backend does"):
        registry.create(Leg.ASR, config("stream_or_batch", [S, T]))


def test_batch_settings_need_a_batching_backend(registry: Registry) -> None:
    registry.create(Leg.ASR, config("batch_timestamps", batch=True))
    with pytest.raises(UnsupportedCapability, match="does not support batching"):
        registry.create(Leg.ASR, config("basic", batch=True))


def test_requests_are_refused_at_call_time(registry: Registry) -> None:
    backend = started(registry, "stream_or_batch")
    with pytest.raises(UnsupportedCapability, match="timestamps"):
        backend.infer(whole(timestamps=True))  # not awaited: must raise immediately
    with pytest.raises(UnsupportedCapability, match="streaming"):
        started(registry, "batch_timestamps").infer(streaming())


def test_batch_requests(registry: Registry) -> None:
    backend = started(registry, "stream_or_batch")
    out = asyncio.run(backend.infer_batch([whole(), whole()]))
    assert [chunk.text for chunk in out] == ["text 0", "text 1"]
    with pytest.raises(UnsupportedCapability, match="not together"):
        asyncio.run(backend.infer_batch([whole(), streaming()]))


def test_unknown_missing_and_dishonest_backends(registry: Registry) -> None:
    with pytest.raises(UnknownBackend, match="registered: basic, batch_timestamps"):
        registry.create(Leg.ASR, config("nope"))
    with pytest.raises(BackendUnavailable, match="needs 'vllm'"):
        registry.create(Leg.ASR, config("missing_runtime")).start()
    registry.register(Leg.ASR, "lying", "tests.fakes:LyingAsr")
    with pytest.raises(BackendContractError, match="no infer_batch"):
        registry.create(Leg.ASR, config("lying"))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(Leg.ASR, "basic", "tests.fakes:BasicAsr")


def test_lifecycle(registry: Registry) -> None:
    backend = registry.create(Leg.ASR, config("basic"))
    with pytest.raises(BackendError, match="not started"):
        backend.infer(whole())
    backend.start()
    with pytest.raises(BackendError, match="already started"):
        backend.start()
    backend.stop()
    with pytest.raises(BackendError, match="not started"):
        backend.infer(whole())
    assert backend._backend.events == ["load", "warmup", "unload"]  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", ["stream_or_batch", "batch_timestamps", "basic"])
def test_contract_final_chunk(registry: Registry, name: str) -> None:
    asyncio.run(check_ends_with_one_final_chunk(started(registry, name), whole()))


def test_closing_a_stream_stops_the_work(registry: Registry) -> None:
    async def scenario() -> None:
        backend = started(registry, "stream_or_batch")
        await check_close_after_first_chunk(backend, streaming())
        assert backend._backend.active == 0  # type: ignore[attr-defined]

    asyncio.run(scenario())
