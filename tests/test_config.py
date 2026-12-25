from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from voxserve.backends.types import Feature
from voxserve.config import ModelConfig, ScalingConfig, load_config

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_are_valid(path: Path) -> None:
    load_config(path)


def test_cpu_configs_ask_for_no_gpu() -> None:
    for path in (p for p in CONFIGS if p.stem.startswith("cpu")):
        cfg = load_config(path)
        assert all(d.scaling.num_gpus == 0 for d in (cfg.asr, cfg.llm, cfg.tts))


def test_batch_settings_require_batching() -> None:
    cfg = load_config(next(p for p in CONFIGS if p.stem == "cpu-batching"))
    assert Feature.BATCHING in cfg.asr.model.required_features


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"revision": None}, "need a pinned revision"),
        ({"revision": "main"}, "pattern"),
        ({"backend": "openai_compatible"}, "cannot be enforced"),
        ({"batchsize": 4}, "Extra inputs"),
        ({"requires": ["telepathy"]}, "requires"),
    ],
)
def test_bad_model_configs_are_refused(overrides: dict[str, Any], message: str) -> None:
    base = {"backend": "onnx", "model_id": "org/model", "revision": "a" * 40}
    with pytest.raises(ValidationError, match=message):
        ModelConfig.model_validate(base | overrides)


def test_replica_bounds_must_be_ordered() -> None:
    with pytest.raises(ValidationError, match="below min_replicas"):
        ScalingConfig(min_replicas=3, max_replicas=2)
