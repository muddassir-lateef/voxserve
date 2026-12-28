import subprocess

import pytest
from pydantic import ValidationError

from voxserve import mps
from voxserve.config import ScalingConfig


def test_no_cap_leaves_the_environment_alone() -> None:
    assert mps.environment(None) == {}
    assert mps.environment(25) == {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "25"}


def test_a_cap_is_a_percentage() -> None:
    with pytest.raises(ValidationError):
        ScalingConfig(gpu_percent=0)
    with pytest.raises(ValidationError):
        ScalingConfig(gpu_percent=101)


def test_a_cap_without_the_daemon_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def dead(*_: object, **__: object) -> None:
        raise subprocess.CalledProcessError(1, mps.CONTROL)

    monkeypatch.setattr(subprocess, "run", dead)
    with pytest.raises(SystemExit, match="needs NVIDIA MPS"):
        mps.require_daemon()
